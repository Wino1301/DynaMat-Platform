"""
Runtime editor dialog for :class:`PlottingConfig`.

Role
----
Modal dialog that exposes every field of :class:`PlottingConfig` in a
tabbed UI (Figure / Style / Fonts / Legend). Emits ``configChanged``
when the user clicks Apply or OK so the embedding plot widget can
re-style without reconstructing. Built around a deep copy of the
input config so Cancel discards changes cleanly.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.plotting.plotting_config` — the config
  dataclass this dialog edits
- :mod:`dynamat.gui.widgets.plotting.base_plot_widget` — opens the
  dialog via :meth:`BasePlotWidget.open_settings_dialog`
"""

import copy
import logging

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTabWidget, QWidget,
    QFormLayout, QGroupBox, QDoubleSpinBox, QSpinBox, QComboBox,
    QCheckBox, QLineEdit, QPushButton, QDialogButtonBox,
)
from PyQt6.QtCore import pyqtSignal

from .plotting_config import PlottingConfig

logger = logging.getLogger(__name__)

# Line style display name -> matplotlib code
LINE_STYLE_OPTIONS = [
    ("Solid", "-"),
    ("Dashed", "--"),
    ("Dash-Dot", "-."),
    ("Dotted", ":"),
]

# Legend location options (matplotlib names)
LEGEND_LOCATIONS = [
    "best", "upper right", "upper left", "lower left",
    "lower right", "right", "center left", "center right",
    "lower center", "upper center", "center",
]

# Color cycle presets: display name -> list or None (backend default)
COLOR_CYCLE_PRESETS = {
    "Default": None,
    "Tab10": [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ],
    "Set1": [
        "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
        "#ffff33", "#a65628", "#f781bf", "#999999",
    ],
    "Dark2": [
        "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e",
        "#e6ab02", "#a6761d", "#666666",
    ],
    "Pastel1": [
        "#fbb4ae", "#b3cde3", "#ccebc5", "#decbe4", "#fed9a6",
        "#ffffcc", "#e5d8bd", "#fddaec", "#f2f2f2",
    ],
}


class PlotSettingsDialog(QDialog):
    """
    Dialog for editing PlottingConfig values at runtime.

    Provides two tabs (Plot Style, Legend) with Apply/OK/Cancel buttons.
    Emits configChanged with an updated PlottingConfig on Apply/OK,
    or the original snapshot on Cancel (for revert).
    """

    configChanged = pyqtSignal(object)  # emits PlottingConfig

    def __init__(self, config: PlottingConfig, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Plot Settings")
        self.setMinimumWidth(380)

        # Snapshot for Cancel revert
        self._original_config = copy.deepcopy(config)
        self._config = copy.deepcopy(config)

        self._build_ui()
        self._load_from_config(self._config)

    # -----------------------------------------------------------------
    # UI construction
    # -----------------------------------------------------------------

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # Tab widget
        tabs = QTabWidget()
        tabs.addTab(self._build_style_tab(), "Plot Style")
        tabs.addTab(self._build_legend_tab(), "Legend")
        tabs.addTab(self._build_export_tab(), "Export")
        layout.addWidget(tabs)

        # Buttons
        btn_layout = QHBoxLayout()
        self._btn_apply = QPushButton("Apply")
        self._btn_ok = QPushButton("OK")
        self._btn_cancel = QPushButton("Cancel")
        btn_layout.addStretch()
        btn_layout.addWidget(self._btn_apply)
        btn_layout.addWidget(self._btn_ok)
        btn_layout.addWidget(self._btn_cancel)
        layout.addLayout(btn_layout)

        self._btn_apply.clicked.connect(self._on_apply)
        self._btn_ok.clicked.connect(self._on_ok)
        self._btn_cancel.clicked.connect(self._on_cancel)

    # -- Tab 1: Plot Style ------------------------------------------------

    def _build_style_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)

        # Title
        title_group = QGroupBox("Title")
        title_form = QFormLayout(title_group)
        self._edit_title = QLineEdit()
        self._edit_title.setPlaceholderText("Keep page title")
        title_form.addRow("Text", self._edit_title)
        outer.addWidget(title_group)

        # Font Sizes
        font_group = QGroupBox("Font Sizes")
        font_form = QFormLayout(font_group)
        self._spin_title_fs = self._make_font_spin()
        self._spin_axis_fs = self._make_font_spin()
        self._spin_tick_fs = self._make_font_spin()
        font_form.addRow("Title", self._spin_title_fs)
        font_form.addRow("Axis Label", self._spin_axis_fs)
        font_form.addRow("Tick Label", self._spin_tick_fs)
        outer.addWidget(font_group)

        # Line Defaults
        line_group = QGroupBox("Line Defaults")
        line_form = QFormLayout(line_group)
        self._spin_line_width = QDoubleSpinBox()
        self._spin_line_width.setRange(0.5, 10.0)
        self._spin_line_width.setSingleStep(0.5)
        self._combo_line_style = QComboBox()
        for display_name, _ in LINE_STYLE_OPTIONS:
            self._combo_line_style.addItem(display_name)
        line_form.addRow("Width", self._spin_line_width)
        line_form.addRow("Style", self._combo_line_style)
        outer.addWidget(line_group)

        # Grid
        grid_group = QGroupBox("Grid")
        grid_form = QFormLayout(grid_group)
        self._chk_grid = QCheckBox()
        self._spin_grid_alpha = QDoubleSpinBox()
        self._spin_grid_alpha.setRange(0.0, 1.0)
        self._spin_grid_alpha.setSingleStep(0.05)
        self._spin_grid_alpha.setDecimals(2)
        self._spin_grid_lw = QDoubleSpinBox()
        self._spin_grid_lw.setRange(0.1, 5.0)
        self._spin_grid_lw.setSingleStep(0.1)
        grid_form.addRow("Show", self._chk_grid)
        grid_form.addRow("Opacity", self._spin_grid_alpha)
        grid_form.addRow("Line Width", self._spin_grid_lw)
        outer.addWidget(grid_group)

        # Color Cycle
        color_group = QGroupBox("Color Cycle")
        color_form = QFormLayout(color_group)
        self._combo_colors = QComboBox()
        for name in COLOR_CYCLE_PRESETS:
            self._combo_colors.addItem(name)
        color_form.addRow("Preset", self._combo_colors)
        outer.addWidget(color_group)

        outer.addStretch()
        return tab

    # -- Tab 2: Legend ----------------------------------------------------

    def _build_legend_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        form = QFormLayout()

        self._chk_legend = QCheckBox()
        self._combo_legend_loc = QComboBox()
        for loc in LEGEND_LOCATIONS:
            self._combo_legend_loc.addItem(loc)
        self._spin_legend_fs = self._make_font_spin()
        self._spin_legend_title_fs = self._make_font_spin()
        self._edit_legend_title = QLineEdit()
        self._edit_legend_title.setPlaceholderText("No title")

        form.addRow("Show Legend", self._chk_legend)
        form.addRow("Location", self._combo_legend_loc)
        form.addRow("Font Size", self._spin_legend_fs)
        form.addRow("Title Font Size", self._spin_legend_title_fs)
        form.addRow("Title Text", self._edit_legend_title)

        outer.addLayout(form)
        outer.addStretch()

        # Toggle dependent controls when Show Legend changes
        self._chk_legend.toggled.connect(self._on_legend_toggled)

        return tab

    # -- Tab 3: Export ----------------------------------------------------

    def _build_export_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)

        # Figure Size
        fig_group = QGroupBox("Figure Size")
        fig_form = QFormLayout(fig_group)
        self._spin_fig_width = QDoubleSpinBox()
        self._spin_fig_width.setRange(2.0, 30.0)
        self._spin_fig_width.setSingleStep(0.5)
        self._spin_fig_width.setSuffix(" in")
        self._spin_fig_height = QDoubleSpinBox()
        self._spin_fig_height.setRange(2.0, 30.0)
        self._spin_fig_height.setSingleStep(0.5)
        self._spin_fig_height.setSuffix(" in")
        fig_form.addRow("Width", self._spin_fig_width)
        fig_form.addRow("Height", self._spin_fig_height)
        outer.addWidget(fig_group)

        # Resolution
        res_group = QGroupBox("Resolution")
        res_form = QFormLayout(res_group)
        self._spin_dpi = QSpinBox()
        self._spin_dpi.setRange(50, 600)
        self._spin_dpi.setSingleStep(50)
        self._spin_dpi.setSuffix(" dpi")
        res_form.addRow("DPI", self._spin_dpi)
        outer.addWidget(res_group)

        outer.addStretch()
        return tab

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _make_font_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(6.0, 36.0)
        spin.setSingleStep(0.5)
        return spin

    def _on_legend_toggled(self, checked: bool):
        self._combo_legend_loc.setEnabled(checked)
        self._spin_legend_fs.setEnabled(checked)
        self._spin_legend_title_fs.setEnabled(checked)
        self._edit_legend_title.setEnabled(checked)

    # -----------------------------------------------------------------
    # Config <-> widgets
    # -----------------------------------------------------------------

    def _load_from_config(self, cfg: PlottingConfig):
        """Populate widgets from a PlottingConfig."""
        self._edit_title.setText(cfg.title or "")
        self._spin_title_fs.setValue(cfg.title_font_size)
        self._spin_axis_fs.setValue(cfg.axis_label_font_size)
        self._spin_tick_fs.setValue(cfg.tick_label_font_size)

        self._spin_line_width.setValue(cfg.line_width)
        # Line style combo
        code_to_idx = {code: i for i, (_, code) in enumerate(LINE_STYLE_OPTIONS)}
        self._combo_line_style.setCurrentIndex(code_to_idx.get(cfg.line_style, 0))

        self._chk_grid.setChecked(cfg.grid_visible)
        self._spin_grid_alpha.setValue(cfg.grid_alpha)
        self._spin_grid_lw.setValue(cfg.grid_line_width)

        # Color cycle
        preset_names = list(COLOR_CYCLE_PRESETS.keys())
        matched = 0  # default to "Default"
        if cfg.color_cycle is not None:
            for i, name in enumerate(preset_names):
                if COLOR_CYCLE_PRESETS[name] == cfg.color_cycle:
                    matched = i
                    break
        self._combo_colors.setCurrentIndex(matched)

        # Legend
        self._chk_legend.setChecked(cfg.legend_visible)
        loc_idx = LEGEND_LOCATIONS.index(cfg.legend_location) if cfg.legend_location in LEGEND_LOCATIONS else 0
        self._combo_legend_loc.setCurrentIndex(loc_idx)
        self._spin_legend_fs.setValue(cfg.legend_font_size)
        self._spin_legend_title_fs.setValue(cfg.legend_title_font_size)
        self._edit_legend_title.setText(cfg.legend_title or "")
        self._on_legend_toggled(cfg.legend_visible)

        # Export
        self._spin_fig_width.setValue(cfg.figsize[0])
        self._spin_fig_height.setValue(cfg.figsize[1])
        self._spin_dpi.setValue(cfg.dpi)

    def _build_config_from_widgets(self) -> PlottingConfig:
        """Build a new PlottingConfig from current widget values."""
        cfg = copy.deepcopy(self._config)

        title_text = self._edit_title.text().strip()
        cfg.title = title_text if title_text else None
        cfg.title_font_size = self._spin_title_fs.value()
        cfg.axis_label_font_size = self._spin_axis_fs.value()
        cfg.tick_label_font_size = self._spin_tick_fs.value()

        cfg.line_width = self._spin_line_width.value()
        style_idx = self._combo_line_style.currentIndex()
        cfg.line_style = LINE_STYLE_OPTIONS[style_idx][1]

        cfg.grid_visible = self._chk_grid.isChecked()
        cfg.grid_alpha = self._spin_grid_alpha.value()
        cfg.grid_line_width = self._spin_grid_lw.value()

        preset_name = self._combo_colors.currentText()
        cfg.color_cycle = COLOR_CYCLE_PRESETS.get(preset_name)

        cfg.legend_visible = self._chk_legend.isChecked()
        cfg.legend_location = self._combo_legend_loc.currentText()
        cfg.legend_font_size = self._spin_legend_fs.value()
        cfg.legend_title_font_size = self._spin_legend_title_fs.value()
        title_text = self._edit_legend_title.text().strip()
        cfg.legend_title = title_text if title_text else None

        # Export
        cfg.figsize = (self._spin_fig_width.value(), self._spin_fig_height.value())
        cfg.dpi = self._spin_dpi.value()

        return cfg

    # -----------------------------------------------------------------
    # Button handlers
    # -----------------------------------------------------------------

    def _on_apply(self):
        cfg = self._build_config_from_widgets()
        self._config = cfg
        self.configChanged.emit(cfg)

    def _on_ok(self):
        self._on_apply()
        self.accept()

    def _on_cancel(self):
        self.configChanged.emit(self._original_config)
        self.reject()
