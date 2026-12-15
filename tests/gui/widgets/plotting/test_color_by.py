"""Tests for dynamat.gui.widgets.plotting.color_by.

Validates that:
- Numbers run along the colormap, equal ones take its middle, and a
  missing value is gray.
- A category's colors follow its names, also when some tests are left out.
- The selector groups the sections, keeps the user's choice across a
  change of tests, and signals only what the user changes.
- The key shows the range of a number or the names of a category, says
  which curves have no value, and is hidden without a field.
"""

from __future__ import annotations

import pytest
from matplotlib import colormaps
from matplotlib.colors import to_hex

from dynamat.gui.widgets.plotting import color_by
from dynamat.gui.widgets.plotting.color_by import (
    CATEGORY_COLORS,
    NO_VALUE_COLOR,
    ColorByCombo,
    ColorByLegend,
    field_colors,
    value_colors,
)
from dynamat.ontology.query.comparison_fields import ComparisonField

RATE = ComparisonField(("Curve", "rate"), "Strain Rate", "/s", (500.0, 1500.0, None))
VELOCITY = ComparisonField(("Test", "v"), "Striker Velocity", "m/s", (18.0, 21.0, 20.0))
MATERIAL = ComparisonField(
    ("Specimen", "m"), "Material", "", ("SS316", "A356", "SS316"), ("A356", "SS316"))


class TestColors:

    def test_ends_of_the_scale(self):
        low, high = (to_hex(colormaps[color_by.VALUE_CMAP](t)) for t in color_by.VALUE_CMAP_RANGE)
        assert field_colors(RATE) == [low, high, NO_VALUE_COLOR]

    def test_equal_numbers_take_the_middle(self):
        colors = value_colors([100.0, 100.0])
        assert colors[0] == colors[1] == value_colors([0.0, 100.0, 200.0])[1]

    def test_no_numbers(self):
        assert value_colors([]) == []
        assert value_colors([None]) == [NO_VALUE_COLOR]

    def test_category(self):
        first, second = CATEGORY_COLORS[:2]
        assert field_colors(MATERIAL) == [second, first, second]

    def test_category_keeps_its_color_without_the_others(self):
        assert field_colors(MATERIAL.among([0, 2])) == [CATEGORY_COLORS[1]] * 2


@pytest.fixture
def combo(qtbot):
    combo = ColorByCombo(plain="One color per curve")
    qtbot.addWidget(combo)
    return combo


def _texts(combo):
    return [combo.itemText(i) for i in range(combo.count())]


class TestCombo:

    def test_sections_are_separated(self, combo):
        combo.set_fields([RATE, VELOCITY, MATERIAL])
        assert _texts(combo) == [
            "One color per curve", "Strain Rate (/s)", "", "Striker Velocity (m/s)", "", "Material"]
        assert combo.field() is None

    def test_choice(self, combo, qtbot):
        combo.set_fields([RATE, VELOCITY, MATERIAL])
        with qtbot.waitSignal(combo.fieldChanged):
            combo.setCurrentIndex(combo.findText("Material"))
        assert combo.field() is MATERIAL

    def test_choice_returns_when_offered_again(self, combo, qtbot):
        combo.set_fields([RATE, MATERIAL])
        combo.setCurrentIndex(combo.findText("Material"))
        with qtbot.assertNotEmitted(combo.fieldChanged):
            combo.set_fields([RATE])
            assert combo.field() is None
            combo.set_fields([VELOCITY, MATERIAL])
        assert combo.field() is MATERIAL

    def test_default_until_the_user_chooses(self, qtbot):
        combo = ColorByCombo()
        qtbot.addWidget(combo)
        assert combo.field() is None and not combo.isEnabled()
        combo.set_fields([RATE, VELOCITY], default=VELOCITY.key)
        assert combo.field() is VELOCITY
        combo.setCurrentIndex(0)
        combo.set_fields([RATE, VELOCITY], default=VELOCITY.key)
        assert combo.field() is RATE

    def test_nothing_to_choose(self, combo):
        combo.set_fields([])
        assert not combo.isEnabled()


class TestLegend:

    @pytest.fixture
    def legend(self, qtbot):
        legend = ColorByLegend(caption="Light gray = excluded")
        qtbot.addWidget(legend)
        return legend

    def test_hidden_without_a_field(self, legend):
        assert legend.isHidden()
        legend.show_field(RATE)
        assert not legend.isHidden()
        legend.show_field(None)
        assert legend.isHidden()

    def test_number(self, legend):
        legend.show_field(RATE.among([0, 1]))
        assert legend._quantity_label.text() == "Strain Rate (/s):"
        assert (legend._min_label.text(), legend._max_label.text()) == ("500", "1500")
        assert not legend._strip.isHidden() and legend._names_label.isHidden()

    def test_missing_values_are_explained(self, legend):
        legend.show_field(RATE)
        assert NO_VALUE_COLOR in legend._names_label.text()
        assert "not&nbsp;recorded" in legend._names_label.text()

    def test_category(self, legend):
        legend.show_field(MATERIAL)
        text = legend._names_label.text()
        assert all(part in text for part in ("A356", "SS316", *CATEGORY_COLORS[:2]))
        assert legend._strip.isHidden() and legend._min_label.isHidden()

    def test_only_the_names_in_view(self, legend):
        legend.show_field(MATERIAL.among([0]))
        assert "A356" not in legend._names_label.text()
        assert CATEGORY_COLORS[1] in legend._names_label.text()

    def test_names_are_not_markup(self, legend):
        legend.show_field(ComparisonField(("Specimen", "x"), "X", "", ("a<b>", "c"), ("a<b>", "c")))
        assert "a&lt;b&gt;" in legend._names_label.text()
