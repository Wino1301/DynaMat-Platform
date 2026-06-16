"""
``SolverSettingsDialog`` — edit the machine-local LS-DYNA solver settings.

Role
----
Modal dialog wrapping :meth:`dynamat.config.Config.set_solver_settings` so
the FEA Batch Runner can configure the LS-DYNA executable + core / memory
allocation from the GUI (the same values otherwise set via
``dynamat --set-lsdyna-exe`` etc.). Loads the current values from
:class:`~dynamat.config.Config`, writes them back to ``paths.json`` on OK.
These are machine-local (never in the data tree), so the dialog edits a
config pointer, not ontology data.

Related Modules
---------------
- :mod:`dynamat.config` — the ``Config`` accessors / ``set_solver_settings``
- :mod:`dynamat.gui.widgets.analysis.shpb_sim.fea_batch_runner_widget` —
  opens this dialog via a "Configure solver..." button
"""
from __future__ import annotations

import logging

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QLineEdit,
    QSpinBox, QPushButton, QDialogButtonBox, QFileDialog,
)

from .....config import Config

logger = logging.getLogger(__name__)


class SolverSettingsDialog(QDialog):
    """Edit ``lsdyna_exe`` / ``sim_ncpu`` / ``sim_memory_gb`` in paths.json."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("LS-DYNA Solver Settings")
        self.setMinimumWidth(560)
        self._build_ui()
        self._load_from_config()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        form = QFormLayout()
        exe_row = QHBoxLayout()
        self._exe_edit = QLineEdit()
        self._exe_edit.setPlaceholderText(
            r"e.g. C:\Program Files\ANSYS Inc\v251\ansys\bin\winx64\lsdyna_dp.exe"
        )
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._on_browse)
        exe_row.addWidget(self._exe_edit, stretch=1)
        exe_row.addWidget(browse)
        form.addRow("LS-DYNA executable:", exe_row)

        self._ncpu_spin = QSpinBox()
        self._ncpu_spin.setRange(1, 1024)
        form.addRow("Solver cores (ncpu):", self._ncpu_spin)

        self._mem_spin = QSpinBox()
        self._mem_spin.setRange(1, 4096)
        self._mem_spin.setSuffix(" GB")
        form.addRow("Solver memory:", self._mem_spin)

        layout.addLayout(form)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _load_from_config(self) -> None:
        exe = Config.lsdyna_exe()
        self._exe_edit.setText(str(exe) if exe else "")
        self._ncpu_spin.setValue(int(Config.sim_ncpu()))
        self._mem_spin.setValue(int(Config.sim_memory_gb()))
        if exe is not None and not exe.exists():
            self._status.setText(
                f"Warning: configured executable does not exist on disk:\n{exe}"
            )

    def _on_browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select LS-DYNA executable", self._exe_edit.text(),
            "Executables (*.exe);;All files (*)",
        )
        if path:
            self._exe_edit.setText(path)

    def _on_ok(self) -> None:
        exe_text = self._exe_edit.text().strip()
        try:
            Config.set_solver_settings(
                lsdyna_exe=exe_text or None,
                sim_ncpu=self._ncpu_spin.value(),
                sim_memory_gb=self._mem_spin.value(),
            )
        except Exception as exc:  # noqa: BLE001 - report inline, keep dialog open
            logger.error("Failed to save solver settings: %s", exc, exc_info=True)
            self._status.setText(f"Could not save settings: {exc}")
            return
        self.accept()
