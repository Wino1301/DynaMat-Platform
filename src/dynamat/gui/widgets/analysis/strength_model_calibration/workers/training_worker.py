"""Background worker for JC-PINN training (single-seed or ensemble)."""

import logging
import threading
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class TrainingWorker(QThread):
    """Run JC-PINN training in a background thread.

    Wraps JCPINNTrainer (single seed) or EnsembleRunner (multi-seed).
    The GUI polls epoch_metrics.csv for live progress updates.

    Signals:
        seed_started: (seed_index, total_seeds) — emitted before each seed.
        finished_ok: dict with training_result, assessment, uncertainty, output_dir.
        finished_error: traceback string.
    """

    seed_started = pyqtSignal(int, int)     # (1-based index, total)
    finished_ok = pyqtSignal(dict)
    finished_error = pyqtSignal(str)

    def __init__(
        self,
        dataset,
        training_config,
        output_dir: Path,
        ensemble_enabled: bool = False,
        ensemble_size: int = 5,
        ontology_manager=None,
        parent=None,
    ):
        super().__init__(parent)
        self.dataset = dataset
        self.training_config = training_config
        self.output_dir = Path(output_dir)
        self.ensemble_enabled = ensemble_enabled
        self.ensemble_size = ensemble_size
        self._om = ontology_manager

        # Stop mechanism — set from GUI via stop_requested.set()
        self.stop_requested = threading.Event()

        # Path to the active epoch_metrics.csv (set once training starts)
        self.active_csv_path: Optional[Path] = None

    def run(self) -> None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

            if self.ensemble_enabled:
                result = self._run_ensemble(device)
            else:
                result = self._run_single(device)

            self.finished_ok.emit(result)

        except Exception:
            msg = traceback.format_exc()
            logger.error(f"Training failed: {msg}")
            self.finished_error.emit(msg)

    def _run_single(self, device: str) -> Dict[str, Any]:
        """Run a single-seed training + assessment + uncertainty."""
        from dynamat.models.JC_PINN.core.training import JCPINNTrainer
        from dynamat.models.JC_PINN.assessment.model_assessor import ModelAssessor
        from dynamat.models.JC_PINN.assessment.uncertainty import HessianUncertainty
        from dynamat.models.JC_PINN.assessment.surfaces import SurfaceGenerator
        import torch

        self.seed_started.emit(1, 1)

        # Train
        trainer = JCPINNTrainer(
            self.dataset, self.training_config, self.output_dir, device,
        )
        trainer._should_stop = lambda: self.stop_requested.is_set()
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

        # Assessment
        E_mpa = None
        if self.dataset.elastic_modulus_gpa is not None:
            E_mpa = self.dataset.elastic_modulus_gpa * 1000.0
        assessor = ModelAssessor(
            training_result.network, training_result.jc_layer,
            self.dataset, self.output_dir, device,
            elastic_modulus=E_mpa,
        )
        assessment = assessor.assess()

        # Uncertainty
        hessian = HessianUncertainty(training_result.jc_layer, device)
        eps_all, edot_all, Tstar_all, sigma_all = [], [], [], []
        for test in self.dataset.tests:
            mask = test.w_point > 0
            eps_all.append(torch.tensor(test.strain[mask], dtype=torch.float32))
            edot_all.append(torch.tensor(test.strain_rate[mask], dtype=torch.float32))
            Tstar_all.append(torch.tensor(test.T_star[mask], dtype=torch.float32))
            sigma_all.append(torch.tensor(test.stress[mask], dtype=torch.float32))

        uncertainty = hessian.compute(
            torch.cat(eps_all), torch.cat(edot_all),
            torch.cat(Tstar_all), torch.cat(sigma_all),
        )

        # Surfaces
        sg = SurfaceGenerator(
            training_result.network, training_result.jc_layer,
            self.output_dir, device, elastic_modulus=E_mpa,
        )
        sg.generate_all(tests=self.dataset.tests)

        return {
            "training_result": training_result,
            "assessment": assessment,
            "uncertainty": uncertainty,
            "output_dir": self.output_dir,
            "stopped_early": False,
        }

    def _run_ensemble(self, device: str) -> Dict[str, Any]:
        """Run ensemble training (N seeds)."""
        from dynamat.models.JC_PINN.ensemble.runner import EnsembleConfig, EnsembleRunner

        ensemble_config = EnsembleConfig(
            n_seeds=self.ensemble_size,
            training_config=self.training_config,
        )

        runner = EnsembleRunner(
            self.dataset, ensemble_config, self.output_dir,
            ontology_manager=self._om, device=device,
        )

        # Inject stop check: the runner calls _run_single_seed for each seed.
        # We track seed progress via the seed_started signal.
        original_run_seed = runner._run_single_seed

        def instrumented_run_seed(seed_idx, seed, label, cfg, *args, **kwargs):
            if self.stop_requested.is_set():
                raise InterruptedError("Stop requested by user")
            self.seed_started.emit(seed_idx, self.ensemble_size)
            # Update active CSV path for this seed
            seed_dir = self.output_dir / label
            self.active_csv_path = seed_dir / "logs" / "epoch_metrics.csv"
            return original_run_seed(seed_idx, seed, label, cfg, *args, **kwargs)

        runner._run_single_seed = instrumented_run_seed

        ensemble_result = runner.run()

        return {
            "training_result": ensemble_result,
            "assessment": None,  # ensemble aggregates internally
            "uncertainty": None,
            "output_dir": self.output_dir,
            "stopped_early": self.stop_requested.is_set(),
        }
