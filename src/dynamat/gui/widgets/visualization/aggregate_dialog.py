"""
Settings dialog + config for the Visualize tab's aggregate overlay.

Role
----
Holds :class:`AggregateConfig` — every knob
:func:`dynamat.analysis.aggregate.aggregate_by_interp` exposes plus the
gate fraction and three display toggles — and :class:`AggregateSettingsDialog`,
the modal editor the "Aggregate..." button pops up.  The dialog is pre-filled
from the selected data's X range so the grid bounds default sensibly, and
returns a validated config the visualization widget feeds to the reducer and
the band renderer.

Ontology Terms
--------------
None — operates on plain numeric settings.

Related Modules
---------------
- :mod:`dynamat.analysis.aggregate` — consumes the config's reducer fields
- :mod:`dynamat.gui.widgets.plotting.aggregate_band` — consumes the display
  toggles
- :mod:`dynamat.gui.widgets.visualization.visualization_widget` — builds the
  dialog and runs the aggregate
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


@dataclass
class AggregateConfig:
    """
    All settings driving one aggregate-overlay render.

    Attributes
    ----------
    x_min, x_max : float
        Inclusive bounds of the shared interpolation grid (abscissa units).
    grid_size : int
        Number of evenly-spaced grid points between ``x_min`` and ``x_max``.
    statistic : str
        ``"median"`` or ``"mean"`` central reducer.
    trim : float
        Per-tail fraction in ``[0, 0.5)`` of runs dropped at each grid point.
    smoothing : float
        Gaussian sigma (grid points) for the central curve; ``0`` disables.
    std_smoothing : float
        Gaussian sigma for the spread band; ``0`` disables.
    ddof : int
        Delta degrees of freedom for the std.
    max_points : int
        First-N row cap per run before interpolation; ``0`` means use all
        rows (mapped to ``None`` at call time by :meth:`resolved_max_points`).
    gate_fraction : float
        Fraction of the selected run count required at a grid point for it to
        count as well-sampled (``min_runs = gate_fraction * n_runs``).
    show_band : bool
        Fill the ``+/-1 sigma`` band over the gated region.
    show_runs : bool
        Overlay every individual run faintly behind the band.
    show_extrapolated : bool
        Draw the dashed median past the gate.
    """

    x_min: float = 0.0
    x_max: float = 0.8
    grid_size: int = 4000
    statistic: str = "median"
    trim: float = 0.10
    smoothing: float = 5.0
    std_smoothing: float = 500.0
    ddof: int = 1
    max_points: int = 0
    gate_fraction: float = 0.6
    show_band: bool = True
    show_runs: bool = False
    show_extrapolated: bool = True

    def make_grid(self) -> np.ndarray:
        """Return the evenly-spaced interpolation grid for these bounds."""
        return np.linspace(self.x_min, self.x_max, self.grid_size)

    def resolved_max_points(self) -> int | None:
        """``max_points`` as the reducer wants it — ``None`` when 0 (all rows)."""
        return self.max_points if self.max_points > 0 else None

    def min_runs(self, n_runs: int) -> float:
        """Gate threshold in absolute run count for a group of ``n_runs``."""
        return self.gate_fraction * n_runs


class AggregateSettingsDialog(QDialog):
    """
    Modal editor for :class:`AggregateConfig`.

    Built from an initial config (typically defaulted with the selected
    data's X range).  On accept, :meth:`config` returns the edited settings.

    Parameters
    ----------
    config : AggregateConfig
        Seed values shown when the dialog opens.
    parent : QWidget, optional
    """

    def __init__(self, config: AggregateConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Aggregate Settings")
        self.setMinimumWidth(360)
        self._build_ui()
        self._load(config)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        grid_box = QGroupBox("Grid")
        grid_form = QFormLayout(grid_box)
        self.x_min = QDoubleSpinBox(decimals=3, minimum=-10.0, maximum=100.0, singleStep=0.05)
        self.x_max = QDoubleSpinBox(decimals=3, minimum=-10.0, maximum=100.0, singleStep=0.05)
        self.grid_size = QSpinBox(minimum=10, maximum=100_000, singleStep=500)
        grid_form.addRow("X min", self.x_min)
        grid_form.addRow("X max", self.x_max)
        grid_form.addRow("Grid points", self.grid_size)
        layout.addWidget(grid_box)

        stat_box = QGroupBox("Reduction")
        stat_form = QFormLayout(stat_box)
        self.statistic = QComboBox()
        self.statistic.addItems(["median", "mean"])
        self.trim = QDoubleSpinBox(decimals=3, minimum=0.0, maximum=0.499, singleStep=0.05)
        self.smoothing = QDoubleSpinBox(decimals=1, minimum=0.0, maximum=10_000.0, singleStep=1.0)
        self.std_smoothing = QDoubleSpinBox(decimals=1, minimum=0.0, maximum=10_000.0, singleStep=10.0)
        self.ddof = QSpinBox(minimum=0, maximum=10)
        self.max_points = QSpinBox(minimum=0, maximum=10_000_000, singleStep=500)
        self.max_points.setSpecialValueText("all")  # shown when value == 0
        self.gate_fraction = QDoubleSpinBox(decimals=2, minimum=0.0, maximum=1.0, singleStep=0.05)
        stat_form.addRow("Statistic", self.statistic)
        stat_form.addRow("Trim (per tail)", self.trim)
        stat_form.addRow("Smoothing (central)", self.smoothing)
        stat_form.addRow("Smoothing (band)", self.std_smoothing)
        stat_form.addRow("ddof", self.ddof)
        stat_form.addRow("Max rows / run", self.max_points)
        stat_form.addRow("Gate fraction", self.gate_fraction)
        layout.addWidget(stat_box)

        disp_box = QGroupBox("Display")
        disp_form = QVBoxLayout(disp_box)
        self.show_band = QCheckBox("Show ±1σ band")
        self.show_extrapolated = QCheckBox("Show extrapolated tail")
        self.show_runs = QCheckBox("Show individual runs (faint)")
        disp_form.addWidget(self.show_band)
        disp_form.addWidget(self.show_extrapolated)
        disp_form.addWidget(self.show_runs)
        layout.addWidget(disp_box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _load(self, config: AggregateConfig) -> None:
        self.x_min.setValue(config.x_min)
        self.x_max.setValue(config.x_max)
        self.grid_size.setValue(config.grid_size)
        self.statistic.setCurrentText(config.statistic)
        self.trim.setValue(config.trim)
        self.smoothing.setValue(config.smoothing)
        self.std_smoothing.setValue(config.std_smoothing)
        self.ddof.setValue(config.ddof)
        self.max_points.setValue(config.max_points)
        self.gate_fraction.setValue(config.gate_fraction)
        self.show_band.setChecked(config.show_band)
        self.show_extrapolated.setChecked(config.show_extrapolated)
        self.show_runs.setChecked(config.show_runs)

    def config(self) -> AggregateConfig:
        """Return the settings currently shown in the dialog."""
        return AggregateConfig(
            x_min=self.x_min.value(),
            x_max=self.x_max.value(),
            grid_size=self.grid_size.value(),
            statistic=self.statistic.currentText(),
            trim=self.trim.value(),
            smoothing=self.smoothing.value(),
            std_smoothing=self.std_smoothing.value(),
            ddof=self.ddof.value(),
            max_points=self.max_points.value(),
            gate_fraction=self.gate_fraction.value(),
            show_band=self.show_band.isChecked(),
            show_extrapolated=self.show_extrapolated.isChecked(),
            show_runs=self.show_runs.isChecked(),
        )
