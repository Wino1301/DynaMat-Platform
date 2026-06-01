"""Unit tests for dynamat.gui.widgets.plotting.plot_settings_dialog.

``PlotSettingsDialog`` is a modal editor for :class:`PlottingConfig`.
It exposes every field across three tabs (Plot Style / Legend /
Export), emits ``configChanged`` on Apply / OK, and reverts on Cancel
by emitting the original snapshot.

Validates that:
- ``LINE_STYLE_OPTIONS`` lists the four documented styles with their
  matplotlib codes.
- ``LEGEND_LOCATIONS`` covers the 11 documented matplotlib names.
- ``COLOR_CYCLE_PRESETS`` includes ``"Default"`` → ``None`` plus
  Tab10 / Set1 / Dark2 / Pastel1 lists.
- Construction takes a ``PlottingConfig`` snapshot — the original is
  deep-copied so caller mutations do not leak into the dialog.
- Widget population: every field on a custom ``PlottingConfig``
  round-trips into the corresponding widget (font sizes, line
  width / style, grid, legend, color cycle preset detection,
  figure size, DPI).
- Building the config from widgets: each widget change is reflected
  in the returned config (line style code, grid toggle, color
  preset, legend title None when empty).
- ``Apply`` emits ``configChanged`` with the edited config.
- ``OK`` emits ``configChanged`` and ``accept``s the dialog.
- ``Cancel`` emits ``configChanged`` with the *original* snapshot
  (revert contract) and ``reject``s.
- Legend toggle gates the dependent widgets (location combo, font
  spins, title edit) — disabled when the legend is hidden.
- Line-style fallback: an unknown ``line_style`` falls back to
  index 0 (Solid) per the dict-lookup default.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from dynamat.gui.widgets.plotting.plot_settings_dialog import (
    COLOR_CYCLE_PRESETS,
    LEGEND_LOCATIONS,
    LINE_STYLE_OPTIONS,
    PlotSettingsDialog,
)
from dynamat.gui.widgets.plotting.plotting_config import PlottingConfig


# ============================================================================
# Module constants
# ============================================================================

class TestLineStyleOptions:

    def test_four_entries(self):
        assert len(LINE_STYLE_OPTIONS) == 4

    def test_codes_cover_matplotlib_styles(self):
        codes = [code for _, code in LINE_STYLE_OPTIONS]
        assert codes == ["-", "--", "-.", ":"]

    def test_solid_is_first(self):
        # Pin order — _load_from_config falls back to index 0 on miss.
        assert LINE_STYLE_OPTIONS[0] == ("Solid", "-")


class TestLegendLocations:

    def test_eleven_entries(self):
        assert len(LEGEND_LOCATIONS) == 11

    def test_best_is_first(self):
        assert LEGEND_LOCATIONS[0] == "best"

    def test_includes_corner_locations(self):
        for loc in ("upper right", "upper left", "lower left", "lower right"):
            assert loc in LEGEND_LOCATIONS


class TestColorCyclePresets:

    def test_default_maps_to_none(self):
        assert COLOR_CYCLE_PRESETS["Default"] is None

    def test_known_presets_present(self):
        for name in ("Default", "Tab10", "Set1", "Dark2", "Pastel1"):
            assert name in COLOR_CYCLE_PRESETS

    def test_tab10_has_ten_colors(self):
        assert len(COLOR_CYCLE_PRESETS["Tab10"]) == 10

    def test_presets_are_hex_strings(self):
        for name, palette in COLOR_CYCLE_PRESETS.items():
            if palette is None:
                continue
            for c in palette:
                assert c.startswith("#")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def custom_config():
    """A non-default config used to confirm every widget round-trips."""
    return PlottingConfig(
        figsize=(7.5, 5.5),
        dpi=180,
        title="My Figure",
        line_width=2.25,
        line_style="--",
        grid_visible=False,
        grid_alpha=0.42,
        grid_line_width=0.9,
        title_font_size=17.0,
        axis_label_font_size=13.5,
        tick_label_font_size=10.5,
        legend_font_size=11.5,
        legend_title_font_size=14.0,
        legend_visible=False,
        legend_location="upper right",
        legend_title="My Series",
        matplotlib_style="seaborn-v0_8",
        plotly_template="plotly_dark",
        color_cycle=list(COLOR_CYCLE_PRESETS["Tab10"]),
    )


@pytest.fixture
def dialog(qtbot, custom_config):
    d = PlotSettingsDialog(custom_config)
    qtbot.addWidget(d)
    return d


# ============================================================================
# Construction & snapshot isolation
# ============================================================================

class TestConstruction:

    def test_window_title(self, qtbot):
        d = PlotSettingsDialog(PlottingConfig())
        qtbot.addWidget(d)
        assert d.windowTitle() == "Plot Settings"

    def test_caller_mutation_does_not_leak(self, qtbot, custom_config):
        d = PlotSettingsDialog(custom_config)
        qtbot.addWidget(d)
        # Mutate the caller's config — dialog should hold its own copy
        custom_config.figsize = (99.0, 99.0)
        # Dialog's internal config is independent
        out = d._build_config_from_widgets()
        assert out.figsize == (7.5, 5.5)


# ============================================================================
# Widget population (_load_from_config)
# ============================================================================

class TestWidgetPopulation:

    def test_title_text_round_trips(self, dialog):
        assert dialog._edit_title.text() == "My Figure"

    def test_title_none_renders_empty(self, qtbot):
        cfg = PlottingConfig(title=None)
        d = PlotSettingsDialog(cfg)
        qtbot.addWidget(d)
        assert d._edit_title.text() == ""

    def test_title_font_size_round_trips(self, dialog):
        assert dialog._spin_title_fs.value() == pytest.approx(17.0)

    def test_axis_label_font_size_round_trips(self, dialog):
        assert dialog._spin_axis_fs.value() == pytest.approx(13.5)

    def test_tick_label_font_size_round_trips(self, dialog):
        assert dialog._spin_tick_fs.value() == pytest.approx(10.5)

    def test_line_width_round_trips(self, dialog):
        assert dialog._spin_line_width.value() == pytest.approx(2.25)

    def test_line_style_dashed_selected(self, dialog):
        # custom_config used line_style="--" → Dashed (index 1)
        assert dialog._combo_line_style.currentText() == "Dashed"

    def test_grid_checkbox_reflects_visible(self, dialog):
        assert dialog._chk_grid.isChecked() is False

    def test_grid_alpha_round_trips(self, dialog):
        assert dialog._spin_grid_alpha.value() == pytest.approx(0.42)

    def test_grid_line_width_round_trips(self, dialog):
        assert dialog._spin_grid_lw.value() == pytest.approx(0.9)

    def test_color_cycle_preset_detected(self, dialog):
        # Tab10 list matches the preset → preset combo lands on Tab10
        assert dialog._combo_colors.currentText() == "Tab10"

    def test_color_cycle_none_maps_to_default(self, qtbot):
        cfg = PlottingConfig(color_cycle=None)
        d = PlotSettingsDialog(cfg)
        qtbot.addWidget(d)
        assert d._combo_colors.currentText() == "Default"

    def test_color_cycle_custom_unknown_falls_back_to_default(self, qtbot):
        cfg = PlottingConfig(color_cycle=["#abcdef", "#fedcba"])
        d = PlotSettingsDialog(cfg)
        qtbot.addWidget(d)
        # No preset matches → falls back to index 0 (Default)
        assert d._combo_colors.currentText() == "Default"

    def test_legend_visibility_round_trips(self, dialog):
        assert dialog._chk_legend.isChecked() is False

    def test_legend_location_round_trips(self, dialog):
        assert dialog._combo_legend_loc.currentText() == "upper right"

    def test_legend_title_round_trips(self, dialog):
        assert dialog._edit_legend_title.text() == "My Series"

    def test_legend_title_none_renders_empty(self, qtbot):
        cfg = PlottingConfig(legend_title=None)
        d = PlotSettingsDialog(cfg)
        qtbot.addWidget(d)
        assert d._edit_legend_title.text() == ""

    def test_figsize_split_into_two_spins(self, dialog):
        assert dialog._spin_fig_width.value() == pytest.approx(7.5)
        assert dialog._spin_fig_height.value() == pytest.approx(5.5)

    def test_dpi_round_trips(self, dialog):
        assert dialog._spin_dpi.value() == 180


# ============================================================================
# Line-style fallback
# ============================================================================

class TestLineStyleFallback:

    def test_unknown_style_falls_back_to_solid(self, qtbot):
        cfg = PlottingConfig(line_style="not_a_style")
        d = PlotSettingsDialog(cfg)
        qtbot.addWidget(d)
        # Pinning the documented fallback: code_to_idx.get(..., 0) -> Solid
        assert d._combo_line_style.currentIndex() == 0
        assert d._combo_line_style.currentText() == "Solid"

    def test_unknown_legend_location_falls_back_to_best(self, qtbot):
        cfg = PlottingConfig(legend_location="totally_invalid_location")
        d = PlotSettingsDialog(cfg)
        qtbot.addWidget(d)
        assert d._combo_legend_loc.currentIndex() == 0


# ============================================================================
# Building config from widgets
# ============================================================================

class TestBuildConfigFromWidgets:

    def test_round_trips_unchanged_widgets(self, dialog, custom_config):
        out = dialog._build_config_from_widgets()
        assert out.figsize == custom_config.figsize
        assert out.dpi == custom_config.dpi
        assert out.line_style == custom_config.line_style
        assert out.legend_visible is False

    def test_line_style_change_reflected(self, dialog):
        dialog._combo_line_style.setCurrentIndex(3)  # Dotted
        out = dialog._build_config_from_widgets()
        assert out.line_style == ":"

    def test_grid_toggle_reflected(self, dialog):
        dialog._chk_grid.setChecked(True)
        out = dialog._build_config_from_widgets()
        assert out.grid_visible is True

    def test_color_preset_change_reflected(self, dialog):
        dialog._combo_colors.setCurrentText("Set1")
        out = dialog._build_config_from_widgets()
        assert out.color_cycle == COLOR_CYCLE_PRESETS["Set1"]

    def test_color_preset_default_maps_to_none(self, dialog):
        dialog._combo_colors.setCurrentText("Default")
        out = dialog._build_config_from_widgets()
        assert out.color_cycle is None

    def test_legend_title_empty_becomes_none(self, dialog):
        dialog._edit_legend_title.setText("   ")  # whitespace-only
        out = dialog._build_config_from_widgets()
        assert out.legend_title is None

    def test_legend_title_non_empty_kept(self, dialog):
        dialog._edit_legend_title.setText("Custom")
        out = dialog._build_config_from_widgets()
        assert out.legend_title == "Custom"

    def test_title_text_kept(self, dialog):
        dialog._edit_title.setText("New Title")
        out = dialog._build_config_from_widgets()
        assert out.title == "New Title"

    def test_title_empty_becomes_none(self, dialog):
        dialog._edit_title.setText("   ")  # whitespace-only
        out = dialog._build_config_from_widgets()
        assert out.title is None

    def test_figsize_tuple_assembled(self, dialog):
        dialog._spin_fig_width.setValue(12.0)
        dialog._spin_fig_height.setValue(8.0)
        out = dialog._build_config_from_widgets()
        assert out.figsize == (12.0, 8.0)


# ============================================================================
# Button handlers
# ============================================================================

class TestButtonHandlers:

    def test_apply_emits_config_changed(self, dialog, qtbot):
        with qtbot.waitSignal(dialog.configChanged, timeout=1000) as blocker:
            dialog._on_apply()
        emitted = blocker.args[0]
        assert isinstance(emitted, PlottingConfig)

    def test_apply_emits_current_widget_values(self, dialog, qtbot):
        dialog._spin_dpi.setValue(200)
        with qtbot.waitSignal(dialog.configChanged, timeout=1000) as blocker:
            dialog._on_apply()
        assert blocker.args[0].dpi == 200

    def test_ok_emits_and_accepts(self, qtbot, custom_config):
        d = PlotSettingsDialog(custom_config)
        qtbot.addWidget(d)
        received = []
        d.configChanged.connect(lambda cfg: received.append(cfg))
        d._on_ok()
        assert len(received) == 1
        # accept() sets result to QDialog.DialogCode.Accepted = 1
        assert d.result() == 1

    def test_cancel_emits_original_snapshot(self, dialog, custom_config, qtbot):
        # Edit a widget so the current widget state differs from the original
        dialog._spin_dpi.setValue(50)
        received = []
        dialog.configChanged.connect(lambda cfg: received.append(cfg))
        dialog._on_cancel()
        # Cancel emits the ORIGINAL dpi, not the edited value
        assert received[0].dpi == custom_config.dpi
        # rejected() → result QDialog.DialogCode.Rejected = 0
        assert dialog.result() == 0


# ============================================================================
# Legend dependent-control gating
# ============================================================================

class TestLegendToggle:

    def test_legend_off_disables_dependent_controls(self, qtbot):
        cfg = PlottingConfig(legend_visible=False)
        d = PlotSettingsDialog(cfg)
        qtbot.addWidget(d)
        assert d._combo_legend_loc.isEnabled() is False
        assert d._spin_legend_fs.isEnabled() is False
        assert d._spin_legend_title_fs.isEnabled() is False
        assert d._edit_legend_title.isEnabled() is False

    def test_legend_on_enables_dependent_controls(self, qtbot):
        cfg = PlottingConfig(legend_visible=True)
        d = PlotSettingsDialog(cfg)
        qtbot.addWidget(d)
        assert d._combo_legend_loc.isEnabled() is True
        assert d._spin_legend_fs.isEnabled() is True
        assert d._spin_legend_title_fs.isEnabled() is True
        assert d._edit_legend_title.isEnabled() is True

    def test_toggling_checkbox_flips_dependent_controls(self, dialog):
        dialog._chk_legend.setChecked(True)
        assert dialog._combo_legend_loc.isEnabled() is True
        dialog._chk_legend.setChecked(False)
        assert dialog._combo_legend_loc.isEnabled() is False
