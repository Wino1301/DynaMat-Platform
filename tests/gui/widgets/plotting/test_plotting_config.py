"""Unit tests for dynamat.gui.widgets.plotting.plotting_config.

``PlottingConfig`` is a pure declarative dataclass — no Qt, no
ontology, no I/O — holding every styling parameter the plotting
widgets honour. Consumers pass it through ``create_plot_widget(..., config=cfg)``
or :meth:`BasePlotWidget.apply_config`.

Validates that:
- Construction without arguments succeeds; every field has a default.
- Documented defaults survive intact (figure geometry, line styling,
  grid, fonts, legend, backend defaults, color_cycle=None).
- Every field round-trips an override value on explicit construction.
- ``color_cycle`` defaults to ``None`` (sentinel for "use backend
  default") and accepts a list when set — distinct from an empty list.
- The dataclass is mutable (``frozen=False`` by default for
  ``@dataclass``) so settings dialogs can patch one field without
  rebuilding the instance.
- The default ``color_cycle = None`` does **not** suffer from the
  mutable-default-argument antipattern (per-instance independence
  when fields hold mutable values).
"""

import pytest

from dynamat.gui.widgets.plotting.plotting_config import PlottingConfig


# ============================================================================
# Defaults
# ============================================================================

class TestDefaults:
    """Every field's default at construction time."""

    def test_constructs_without_arguments(self):
        cfg = PlottingConfig()
        assert isinstance(cfg, PlottingConfig)

    def test_figsize_default(self):
        assert PlottingConfig().figsize == (10, 6)

    def test_dpi_default(self):
        assert PlottingConfig().dpi == 100

    def test_line_width_default(self):
        assert PlottingConfig().line_width == pytest.approx(1.5)

    def test_line_style_default(self):
        assert PlottingConfig().line_style == "-"

    def test_grid_visible_default(self):
        assert PlottingConfig().grid_visible is True

    def test_grid_alpha_default(self):
        assert PlottingConfig().grid_alpha == pytest.approx(0.3)

    def test_grid_line_width_default(self):
        assert PlottingConfig().grid_line_width == pytest.approx(0.5)

    def test_title_font_size_default(self):
        assert PlottingConfig().title_font_size == pytest.approx(16.0)

    def test_axis_label_font_size_default(self):
        assert PlottingConfig().axis_label_font_size == pytest.approx(14.0)

    def test_tick_label_font_size_default(self):
        assert PlottingConfig().tick_label_font_size == pytest.approx(12.0)

    def test_legend_font_size_default(self):
        assert PlottingConfig().legend_font_size == pytest.approx(12.0)

    def test_legend_title_font_size_default(self):
        assert PlottingConfig().legend_title_font_size == pytest.approx(13.0)

    def test_legend_visible_default(self):
        assert PlottingConfig().legend_visible is True

    def test_legend_location_default(self):
        assert PlottingConfig().legend_location == "best"

    def test_legend_title_default(self):
        assert PlottingConfig().legend_title is None

    def test_matplotlib_style_default(self):
        assert PlottingConfig().matplotlib_style == "default"

    def test_plotly_template_default(self):
        assert PlottingConfig().plotly_template == "plotly_white"

    def test_color_cycle_default(self):
        assert PlottingConfig().color_cycle is None


# ============================================================================
# Override round-trips
# ============================================================================

class TestOverrides:
    """Each field accepts an explicit value and stores it verbatim."""

    def test_figsize_override(self):
        assert PlottingConfig(figsize=(12, 8)).figsize == (12, 8)

    def test_dpi_override(self):
        assert PlottingConfig(dpi=300).dpi == 300

    def test_line_width_override(self):
        assert PlottingConfig(line_width=2.5).line_width == pytest.approx(2.5)

    def test_line_style_override(self):
        assert PlottingConfig(line_style="--").line_style == "--"

    def test_grid_visible_override(self):
        assert PlottingConfig(grid_visible=False).grid_visible is False

    def test_grid_alpha_override(self):
        assert PlottingConfig(grid_alpha=0.7).grid_alpha == pytest.approx(0.7)

    def test_grid_line_width_override(self):
        assert PlottingConfig(grid_line_width=1.2).grid_line_width == pytest.approx(1.2)

    def test_title_font_size_override(self):
        assert PlottingConfig(title_font_size=20.0).title_font_size == pytest.approx(20.0)

    def test_axis_label_font_size_override(self):
        assert PlottingConfig(axis_label_font_size=18.0).axis_label_font_size == pytest.approx(18.0)

    def test_tick_label_font_size_override(self):
        assert PlottingConfig(tick_label_font_size=10.0).tick_label_font_size == pytest.approx(10.0)

    def test_legend_font_size_override(self):
        assert PlottingConfig(legend_font_size=11.0).legend_font_size == pytest.approx(11.0)

    def test_legend_title_font_size_override(self):
        assert PlottingConfig(legend_title_font_size=15.0).legend_title_font_size == pytest.approx(15.0)

    def test_legend_visible_override(self):
        assert PlottingConfig(legend_visible=False).legend_visible is False

    def test_legend_location_override(self):
        assert PlottingConfig(legend_location="upper right").legend_location == "upper right"

    def test_legend_title_override(self):
        assert PlottingConfig(legend_title="Specimens").legend_title == "Specimens"

    def test_matplotlib_style_override(self):
        assert PlottingConfig(matplotlib_style="ggplot").matplotlib_style == "ggplot"

    def test_plotly_template_override(self):
        assert PlottingConfig(plotly_template="plotly_dark").plotly_template == "plotly_dark"

    def test_color_cycle_override(self):
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        assert PlottingConfig(color_cycle=palette).color_cycle == palette


# ============================================================================
# Mutable-default safety + mutability
# ============================================================================

class TestMutability:
    """Per-instance independence and runtime patchability."""

    def test_instance_fields_are_mutable(self):
        cfg = PlottingConfig()
        cfg.figsize = (8, 4)
        cfg.dpi = 200
        assert cfg.figsize == (8, 4)
        assert cfg.dpi == 200

    def test_color_cycle_none_default_is_not_shared(self):
        """Two fresh instances each see ``None``; assigning to one does not leak."""
        a = PlottingConfig()
        b = PlottingConfig()
        assert a.color_cycle is None
        assert b.color_cycle is None
        a.color_cycle = ["red"]
        assert b.color_cycle is None

    def test_color_cycle_list_override_is_independent_per_instance(self):
        a = PlottingConfig(color_cycle=["red", "blue"])
        b = PlottingConfig(color_cycle=["green", "yellow"])
        a.color_cycle.append("purple")
        assert b.color_cycle == ["green", "yellow"]


# ============================================================================
# Publication-quality preset example from the docstring
# ============================================================================

class TestDocstringPreset:
    """Pin the publication-quality preset documented in the class
    docstring — guards against silent drift between docstring and code."""

    def test_publication_preset_round_trips(self):
        cfg = PlottingConfig(
            figsize=(8, 6),
            dpi=300,
            title_font_size=18.0,
            axis_label_font_size=16.0,
            line_width=2.0,
            grid_alpha=0.2,
        )
        assert cfg.figsize == (8, 6)
        assert cfg.dpi == 300
        assert cfg.title_font_size == pytest.approx(18.0)
        assert cfg.axis_label_font_size == pytest.approx(16.0)
        assert cfg.line_width == pytest.approx(2.0)
        assert cfg.grid_alpha == pytest.approx(0.2)
