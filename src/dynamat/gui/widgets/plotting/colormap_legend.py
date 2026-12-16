"""Reusable colormap-legend widget for rate-coded plots.

Role
----
Renders a horizontal matplotlib-colormap gradient strip flanked by
minimum / maximum value labels and a quantity label.  Intended as the
companion to a plot whose traces are coloured by a scalar quantity
(strain rate, temperature, peak stress, …) — the legend communicates
the colormap encoding without occupying space inside the plot itself
and without depending on backend-specific colorbar support.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.plotting.aggregate_band` — the sibling
  overlay widget these legends usually accompany
- :mod:`dynamat.gui.widgets.plotting.color_by` — ``ColorByLegend``, the
  subclass for a value the user chooses (Dataset page, Visualize tab)

Used directly by the calibration wizard pages whose curves are always
colored by strain rate.

Public API
----------
- :class:`ColormapLegend`
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QImage, QPixmap
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QSizePolicy, QWidget,
)


class ColormapLegend(QWidget):
    """Horizontal colormap strip with min/max value labels.

    Parameters
    ----------
    cmap_name : str, default ``"plasma"``
        Name of a matplotlib colormap (anything resolvable through
        :mod:`matplotlib.colormaps`).  Used to pre-render the gradient
        pixmap at construction time.
    cmap_range : tuple of float, default ``(0.0, 1.0)``
        Part of the colormap the strip shows, when the traces use only
        that part.
    quantity_label : str, default ``"Value"``
        Short noun + unit shown to the left of the strip, e.g.
        ``"Strain rate (/s)"`` or ``"Temperature (K)"``.  Set to an
        empty string to suppress the label.
    value_format : str, default ``"{:.0f}"``
        Python format string applied to the min / max endpoint values
        in :meth:`set_range`.  Override when the quantity needs
        decimals (``"{:.2f}"``) or scientific notation (``"{:.2e}"``).
    caption : str or None, optional
        Optional leading caption rendered before the quantity label
        (typeset gray + italic).  Useful when the colormap is part of a
        larger encoding story, e.g.
        ``"Gray = excluded · Color = used for training"``.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    GRADIENT_WIDTH : int
        Source-pixmap width in pixels (the strip itself stretches with
        the parent layout via ``setScaledContents``).
    GRADIENT_HEIGHT : int
        Source-pixmap height in pixels.

    Examples
    --------
    >>> legend = ColormapLegend(                                # doctest: +SKIP
    ...     cmap_name="plasma",
    ...     quantity_label="Strain rate (/s)",
    ... )
    >>> layout.addWidget(legend)                                # doctest: +SKIP
    >>> legend.set_range(50.0, 8000.0)                          # doctest: +SKIP
    """

    GRADIENT_WIDTH = 200
    GRADIENT_HEIGHT = 14

    def __init__(
        self,
        cmap_name: str = "plasma",
        quantity_label: str = "Value",
        value_format: str = "{:.0f}",
        caption: str | None = None,
        parent: QWidget | None = None,
        cmap_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        super().__init__(parent)
        self._value_format = value_format

        self._min_label = QLabel("—")
        self._max_label = QLabel("—")
        self._strip = QLabel()
        self._strip.setFixedHeight(self.GRADIENT_HEIGHT)
        self._strip.setMinimumWidth(120)
        self._strip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._strip.setPixmap(self._make_gradient_pixmap(cmap_name, cmap_range))
        self._strip.setScaledContents(True)
        self._strip.setStyleSheet("border: 1px solid #999;")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(6)
        # Caption label is always created (hidden when empty) so callers
        # can update it later — e.g. a model-keyed legend caption that is
        # only known once the active constitutive model is resolved.
        self._caption_label = QLabel(caption or "")
        self._caption_label.setStyleSheet("color: gray; font-style: italic;")
        self._caption_label.setVisible(bool(caption))
        layout.addWidget(self._caption_label)
        self._quantity_label = QLabel()
        self.set_quantity_label(quantity_label)
        layout.addWidget(self._quantity_label)
        layout.addWidget(self._min_label)
        layout.addWidget(self._strip, stretch=1)
        layout.addWidget(self._max_label)

    def set_caption(self, text: str) -> None:
        """Update the leading caption (hidden when ``text`` is empty)."""
        self._caption_label.setText(text or "")
        self._caption_label.setVisible(bool(text))

    def set_quantity_label(self, text: str) -> None:
        """Update the noun + unit before the strip (hidden when empty)."""
        self._quantity_label.setText(f"{text}:" if text else "")
        self._quantity_label.setVisible(bool(text))

    @classmethod
    def _make_gradient_pixmap(
        cls, cmap_name: str, cmap_range: tuple[float, float] = (0.0, 1.0),
    ) -> QPixmap:
        """Build a horizontal gradient pixmap from a matplotlib colormap.

        Sampled at integer pixel positions across the source width;
        ``setScaledContents`` on the host label stretches the result to
        fit the available width.  Called once per instance — caching
        per colormap-name is not implemented because the build cost is
        negligible (a few hundred ``setPixel`` calls).
        """
        from matplotlib import colormaps

        cmap = colormaps[cmap_name]
        w, h = cls.GRADIENT_WIDTH, cls.GRADIENT_HEIGHT
        img = QImage(w, h, QImage.Format.Format_RGB32)
        for x in range(w):
            first, last = cmap_range
            t = first + (last - first) * x / max(w - 1, 1)
            r, g, b, _ = cmap(t)
            rgb = QColor.fromRgbF(r, g, b).rgb()
            for y in range(h):
                img.setPixel(x, y, rgb)
        return QPixmap.fromImage(img)

    def set_range(self, v_min: float, v_max: float) -> None:
        """Update the labelled colormap endpoints.

        Both endpoints are formatted through ``value_format`` from the
        constructor.  Equal endpoints render the same value twice
        rather than collapsing the strip — callers handle the
        "all-equal" colormap case (typically by mapping every trace to
        the colormap's midpoint).
        """
        self._min_label.setText(self._value_format.format(v_min))
        self._max_label.setText(self._value_format.format(v_max))
