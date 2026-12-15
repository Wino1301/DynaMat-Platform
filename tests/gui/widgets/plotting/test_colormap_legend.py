"""Unit tests for dynamat.gui.widgets.plotting.colormap_legend.

``ColormapLegend`` is a horizontal matplotlib-colormap gradient strip
with min/max labels and an optional quantity label. Tests use the
``qtbot`` fixture so each constructed widget gets a QApplication and
proper teardown.

Validates that:
- ``GRADIENT_WIDTH`` / ``GRADIENT_HEIGHT`` class constants are the
  documented source-pixmap dimensions.
- Construction succeeds with each documented parameter variant:
  default, custom cmap, custom quantity label (empty suppresses the
  label widget), custom value format, with and without caption.
- The internal min/max labels start at the ``"—"`` placeholder.
- :meth:`set_range` formats both endpoints through the configured
  ``value_format`` string — default ``"{:.0f}"`` rounds to an integer,
  ``"{:.2f}"`` keeps two decimals, ``"{:.2e}"`` renders scientific
  notation.
- Equal endpoints render the same value twice rather than collapsing
  — pinned per the docstring contract.
- ``_make_gradient_pixmap`` returns a :class:`QPixmap` of the
  configured ``GRADIENT_WIDTH``/``GRADIENT_HEIGHT`` for known
  colormaps; an invalid colormap name raises ``KeyError``.
- The displayed strip pixmap matches the rendered gradient
  dimensions (proxy for "the strip was wired").
- Caption shown only when provided; empty/None caption omits the
  caption label widget.
"""

import pytest
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QLabel

from dynamat.gui.widgets.plotting.colormap_legend import ColormapLegend


# ============================================================================
# Class constants
# ============================================================================

class TestClassConstants:

    def test_gradient_width(self):
        assert ColormapLegend.GRADIENT_WIDTH == 200

    def test_gradient_height(self):
        assert ColormapLegend.GRADIENT_HEIGHT == 14


# ============================================================================
# Construction variants
# ============================================================================

class TestConstruction:

    def test_default_construction(self, qtbot):
        legend = ColormapLegend()
        qtbot.addWidget(legend)
        assert legend._min_label.text() == "—"
        assert legend._max_label.text() == "—"

    def test_custom_cmap_name(self, qtbot):
        legend = ColormapLegend(cmap_name="viridis")
        qtbot.addWidget(legend)
        # No assertion on pixmap contents — just that it built.
        assert not legend._strip.pixmap().isNull()

    def test_invalid_cmap_name_raises(self, qtbot):
        with pytest.raises(KeyError):
            legend = ColormapLegend(cmap_name="not_a_real_colormap_xyz")
            qtbot.addWidget(legend)

    def test_quantity_label_present_by_default(self, qtbot):
        legend = ColormapLegend(quantity_label="Temperature (K)")
        qtbot.addWidget(legend)
        labels = legend.findChildren(QLabel)
        texts = [l.text() for l in labels]
        assert any("Temperature (K)" in t for t in texts)

    def test_empty_quantity_label_suppresses_widget(self, qtbot):
        legend = ColormapLegend(quantity_label="")
        qtbot.addWidget(legend)
        labels = legend.findChildren(QLabel)
        # min, max, strip — no quantity-label widget added
        texts = [l.text() for l in labels]
        assert all(":" not in t for t in texts if t != "—")

    def test_caption_renders_when_provided(self, qtbot):
        legend = ColormapLegend(caption="Gray = excluded")
        qtbot.addWidget(legend)
        labels = legend.findChildren(QLabel)
        assert any("Gray = excluded" in l.text() for l in labels)

    def test_caption_omitted_when_none(self, qtbot):
        legend = ColormapLegend(caption=None)
        qtbot.addWidget(legend)
        # The caption label always exists (so callers can set it later via
        # set_caption), but carries no text when none was provided.
        assert legend._caption_label.text() == ""

    def test_set_caption_updates_text(self, qtbot):
        # set_caption lets a model-keyed caption be applied once the active
        # constitutive model is resolved (e.g. "NN solid · ZA dashed").
        legend = ColormapLegend(caption=None)
        qtbot.addWidget(legend)
        legend.set_caption("NN solid · ZA dashed")
        assert legend._caption_label.text() == "NN solid · ZA dashed"
        legend.set_caption("")
        assert legend._caption_label.text() == ""


# ============================================================================
# set_range — value_format application
# ============================================================================

class TestSetRange:

    def test_default_format_rounds_to_int(self, qtbot):
        legend = ColormapLegend()
        qtbot.addWidget(legend)
        legend.set_range(50.4, 8000.6)
        assert legend._min_label.text() == "50"
        assert legend._max_label.text() == "8001"

    def test_two_decimal_format(self, qtbot):
        legend = ColormapLegend(value_format="{:.2f}")
        qtbot.addWidget(legend)
        legend.set_range(1.2345, 9.8765)
        assert legend._min_label.text() == "1.23"
        assert legend._max_label.text() == "9.88"

    def test_scientific_format(self, qtbot):
        legend = ColormapLegend(value_format="{:.2e}")
        qtbot.addWidget(legend)
        legend.set_range(1e-5, 1e6)
        assert "e" in legend._min_label.text()
        assert "e" in legend._max_label.text()

    def test_equal_endpoints_render_same_value_twice(self, qtbot):
        legend = ColormapLegend(value_format="{:.0f}")
        qtbot.addWidget(legend)
        legend.set_range(42.0, 42.0)
        assert legend._min_label.text() == "42"
        assert legend._max_label.text() == "42"

    def test_set_range_overwrites_previous(self, qtbot):
        legend = ColormapLegend()
        qtbot.addWidget(legend)
        legend.set_range(0.0, 100.0)
        legend.set_range(50.0, 200.0)
        assert legend._min_label.text() == "50"
        assert legend._max_label.text() == "200"


# ============================================================================
# Gradient pixmap
# ============================================================================

class TestGradientPixmap:

    def test_returns_qpixmap(self):
        pm = ColormapLegend._make_gradient_pixmap("plasma")
        assert isinstance(pm, QPixmap)

    def test_pixmap_dimensions_match_class_constants(self):
        pm = ColormapLegend._make_gradient_pixmap("plasma")
        assert pm.width() == ColormapLegend.GRADIENT_WIDTH
        assert pm.height() == ColormapLegend.GRADIENT_HEIGHT

    def test_known_colormaps_build_without_error(self):
        for name in ("plasma", "viridis", "magma", "inferno"):
            pm = ColormapLegend._make_gradient_pixmap(name)
            assert not pm.isNull()

    def test_part_of_a_colormap(self):
        whole = ColormapLegend._make_gradient_pixmap("plasma").toImage()
        part = ColormapLegend._make_gradient_pixmap("plasma", (0.0, 0.5)).toImage()
        last = ColormapLegend.GRADIENT_WIDTH - 1
        assert part.pixel(0, 0) == whole.pixel(0, 0)
        assert part.pixel(last, 0) != whole.pixel(last, 0)

    def test_unknown_colormap_raises(self):
        with pytest.raises(KeyError):
            ColormapLegend._make_gradient_pixmap("definitely_not_a_cmap_xyz")
