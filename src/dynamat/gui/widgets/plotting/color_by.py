"""
Coloring a plot's curves by a value of their test.

Role
----
The GUI half of :mod:`dynamat.ontology.query.comparison_fields`: the
"Color by" selector (:class:`ColorByCombo`), the colors of the chosen
value (:func:`field_colors`) and their key (:class:`ColorByLegend`).
Numbers run along a colormap, categories take fixed colors, and a curve
whose test lacks the value is gray.

Both the calibration wizard's Dataset page and the Visualize tab use it.

Ontology Terms
--------------
No ``dyn:`` terms referenced directly; names and units arrive resolved on
the :class:`~dynamat.ontology.query.comparison_fields.ComparisonField`.

Related Modules
---------------
- :mod:`dynamat.ontology.query.comparison_fields` -- which values there are
- :mod:`dynamat.gui.widgets.plotting.colormap_legend` -- the strip
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QLabel, QWidget

from ....ontology.query.comparison_fields import (
    ComparisonField,
    FieldKey,
    format_number,
)
from .colormap_legend import ColormapLegend

#: Colormap of a number, and the part of it used: plasma's last tenth is a
#: yellow that does not show on a white plot.
VALUE_CMAP = "plasma"
VALUE_CMAP_RANGE = (0.0, 0.9)

#: Colors of the categories, in this order.  Neighbors stay apart for
#: color-blind readers, so more categories than this are not offered
#: rather than given repeated or made-up colors.
CATEGORY_COLORS = (
    "#257de0", "#f47230", "#00b894", "#f2a600",
    "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)

#: A curve whose test does not have the value.
NO_VALUE_COLOR = "#9c9c9c"

# Between the selector's sections (curve, test, specimen values).
_SEPARATOR = object()


def field_colors(field: ComparisonField) -> list[str]:
    """
    One hex color per value of *field*.

    Parameters
    ----------
    field : ComparisonField
        A number, or a category with at most ``len(CATEGORY_COLORS)`` names.

    Returns
    -------
    list of str
        In the order of ``field.values``; :data:`NO_VALUE_COLOR` where
        there is none.
    """
    if field.names:
        colors = dict(zip(field.names, CATEGORY_COLORS))
        return [colors.get(v, NO_VALUE_COLOR) for v in field.values]
    return value_colors(field.values)


def value_colors(values: Sequence[float | None]) -> list[str]:
    """
    Hex colors of numbers along the colormap, lowest to highest.

    Parameters
    ----------
    values : sequence of (float or None)
        ``None`` gets :data:`NO_VALUE_COLOR`.

    Returns
    -------
    list of str
        Equal numbers all get the middle of the colormap.
    """
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    numbers = [v for v in values if v is not None]
    low, high = (min(numbers), max(numbers)) if numbers else (0.0, 0.0)
    first, last = VALUE_CMAP_RANGE
    cmap = colormaps[VALUE_CMAP]

    def color(value: float | None) -> str:
        if value is None:
            return NO_VALUE_COLOR
        position = (value - low) / (high - low) if high > low else 0.5
        return to_hex(cmap(first + position * (last - first)))

    return [color(v) for v in values]


class ColorByLegend(ColormapLegend):
    """
    Key to the colors of :func:`field_colors`; hidden until there is a field.

    Parameters
    ----------
    caption : str or None, optional
        Leading text, as for :class:`ColormapLegend`.
    parent : QWidget, optional
    """

    def __init__(self, caption: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(
            cmap_name=VALUE_CMAP, cmap_range=VALUE_CMAP_RANGE, caption=caption, parent=parent)
        self._names_label = QLabel()
        self._names_label.setTextFormat(Qt.TextFormat.RichText)
        self._names_label.setWordWrap(True)
        self.layout().addWidget(self._names_label, stretch=1)
        self.show_field(None)

    def show_field(self, field: ComparisonField | None) -> None:
        """Explain the colors *field* gives its values; ``None`` hides the key."""
        self.setVisible(field is not None)
        if field is None:
            return
        self.set_quantity_label(field.label)
        numbers = [v for v in field.values if v is not None and not field.names]
        if numbers:
            self._min_label.setText(format_number(min(numbers)))
            self._max_label.setText(format_number(max(numbers)))
        for part in (self._min_label, self._strip, self._max_label):
            part.setVisible(bool(numbers))

        named = [(name, color) for name, color in zip(field.names, CATEGORY_COLORS)
                 if name in field.values]
        if None in field.values:
            named.append(("not recorded", NO_VALUE_COLOR))
        # Spaces inside a name do not break, so a line ends between names.
        self._names_label.setText(" &nbsp; ".join(
            f'<span style="color:{color};font-size:large">&#9632;</span>&nbsp;'
            + escape(name).replace(" ", "&nbsp;").replace("-", "&#8209;")
            for name, color in named
        ))
        self._names_label.setVisible(bool(named))


class ColorByCombo(QComboBox):
    """
    Selector of the value the curves are colored by.

    The user's choice outlives a change of the loaded tests: when the new
    ones do not differ in it, the default shows until some do again.

    Parameters
    ----------
    plain : str, optional
        Text of a first entry that stands for no value (:meth:`field` is
        then ``None``); without it there is always a value to color by.
    parent : QWidget, optional

    Signals
    -------
    fieldChanged()
        The user chose another value.  Not emitted by :meth:`set_fields`.
    """

    fieldChanged = pyqtSignal()

    def __init__(self, plain: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._plain = plain
        self._fields: list[ComparisonField | None | object] = []
        self._wanted: FieldKey | None = None
        self.setToolTip("Color the curves by a value that differs between their tests")
        self.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(24)
        self.set_fields([])
        self.currentIndexChanged.connect(self._on_changed)

    def set_fields(
        self, fields: Sequence[ComparisonField], default: FieldKey | None = None,
    ) -> None:
        """
        Offer *fields*, keeping the user's choice when it is among them.

        Parameters
        ----------
        fields : sequence of ComparisonField
            As listed by ``differing_fields``: grouped by section.
        default : key, optional
            Shown until the user chooses; else the first entry.
        """
        self._fields = [] if self._plain is None else [None]
        for field in fields:
            previous = self._fields[-1] if self._fields else None
            if isinstance(previous, ComparisonField) and previous.key[0] != field.key[0]:
                self._fields.append(_SEPARATOR)
            self._fields.append(field)

        blocked = self.blockSignals(True)
        self.clear()
        for field in self._fields:
            if field is _SEPARATOR:
                self.insertSeparator(self.count())
            else:
                self.addItem(self._plain if field is None else field.label)
        keys = [getattr(field, "key", None) for field in self._fields]
        chosen = next((k for k in (self._wanted, default) if k is not None and k in keys), None)
        self.setCurrentIndex(keys.index(chosen) if chosen else min(0, self.count() - 1))
        self.setEnabled(self.count() > 1)
        self.blockSignals(blocked)

    def field(self) -> ComparisonField | None:
        """The chosen value, or ``None`` for plain colors."""
        index = self.currentIndex()
        return self._fields[index] if 0 <= index < len(self._fields) else None

    def _on_changed(self, _index: int) -> None:
        field = self.field()
        self._wanted = None if field is None else field.key
        self.fieldChanged.emit()
