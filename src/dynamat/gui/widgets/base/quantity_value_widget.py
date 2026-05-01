"""
Compound widget for entering ``qudt:QuantityValue`` measurements.

Role
----
The platform's canonical input for any measurement that needs to be
serialised as a ``qudt:QuantityValue`` blank node. Combines a numeric
spinbox, a unit dropdown populated from QUDT, and an optional
uncertainty spinbox (``qudt:standardUncertainty``). Produced by the
form builder for every property whose range is ``qudt:QuantityValue``;
read by :func:`~dynamat.gui.parsers.rdf_core.create_quantity_value`
when serialising form data to RDF.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — BNode shape this widget produces
- ``qudt:numericValue`` / ``qudt:unit`` / ``qudt:hasQuantityKind`` /
  ``qudt:standardUncertainty`` — properties on the QV BNode

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` — consumes :meth:`getData` output
  to build the BNode
- :mod:`dynamat.ontology.qudt` — supplies the unit list driving the
  combo box
- :mod:`dynamat.gui.core.widget_factory` — instantiates the widget
  per ontology property metadata
"""

import logging
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QWidget,
)

logger = logging.getLogger(__name__)


class QuantityValueWidget(QWidget):
    """
    Numeric value + unit dropdown + optional uncertainty.

    Builds a horizontal layout with three controls: a value spinbox,
    a QUDT unit combo, and a hidden-by-default uncertainty spinbox.
    The unit combo is populated from ``available_units`` (typically
    QUDT units filtered by ``quantity_kind``); selection defaults to
    ``default_unit`` when present in the list. :meth:`getData` returns
    the canonical dict consumed by the RDF writer.

    Parameters
    ----------
    default_unit : str or None, optional
        Prefixed or full unit URI selected by default. Falls back to
        the first entry in ``available_units`` when no match is found.
    available_units : list, optional
        Iterable of QUDT unit info objects with ``.symbol``, ``.uri``,
        and optionally ``.label`` / ``.is_default`` attributes.
    property_uri : str or None, optional
        Property URI this widget represents in the form. Stored for
        downstream introspection; not used internally.
    quantity_kind : str or None, optional
        ``qudt:hasQuantityKind`` URI written into the BNode by
        :meth:`getData`.
    show_uncertainty : bool, optional
        When ``True``, the ± symbol and uncertainty spinbox are
        visible. Default ``False``.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    valueChanged : pyqtSignal[float]
        Emitted when the numeric spinbox value changes.
    unitChanged : pyqtSignal[str]
        Emitted with the unit symbol when the unit combo changes.
    uncertaintyChanged : pyqtSignal[float]
        Emitted when the uncertainty spinbox value changes.
    dataChanged : pyqtSignal
        Emitted on any of the three changes above. Convenience for
        consumers that just need a "something changed" trigger.

    See Also
    --------
    dynamat.gui.parsers.rdf_core.create_quantity_value : Serialises
        :meth:`getData` output to a ``qudt:QuantityValue`` BNode.

    Examples
    --------
    >>> from PyQt6.QtWidgets import QApplication
    >>> app = QApplication.instance() or QApplication([])
    >>> w = QuantityValueWidget(quantity_kind="qkdv:Length")  # doctest: +SKIP
    >>> w.setValue(6.34)                                       # doctest: +SKIP
    >>> data = w.getData()                                     # doctest: +SKIP
    >>> data["pattern"]                                        # doctest: +SKIP
    'quantity_value'
    """

    valueChanged = pyqtSignal(float)
    unitChanged = pyqtSignal(str)
    uncertaintyChanged = pyqtSignal(float)
    dataChanged = pyqtSignal()

    def __init__(
        self,
        default_unit: str | None = None,
        available_units: list | None = None,
        property_uri: str | None = None,
        quantity_kind: str | None = None,
        show_uncertainty: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self.default_unit = default_unit
        self.available_units = available_units or []
        self.property_uri = property_uri
        self.quantity_kind = quantity_kind
        self._show_uncertainty = show_uncertainty

        self._setup_ui()
        self._populate_units()
        self._connect_signals()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the value / unit / uncertainty layout."""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)

        self.value_spinbox = QDoubleSpinBox()
        self.value_spinbox.setMinimum(0.0)
        self.value_spinbox.setMaximum(1e10)
        self.value_spinbox.setDecimals(6)
        self.value_spinbox.setSingleStep(0.1)
        self.value_spinbox.setValue(0.0)
        self.value_spinbox.setMinimumWidth(100)
        layout.addWidget(self.value_spinbox, 1)

        self.unit_combobox = QComboBox()
        self.unit_combobox.setMinimumWidth(100)
        self.unit_combobox.setMaximumWidth(120)
        self.unit_combobox.setStyleSheet(
            "QComboBox { border: 1px solid gray; padding: 2px; }"
        )
        layout.addWidget(self.unit_combobox, 0)

        self.uncertainty_label = QLabel("±")
        self.uncertainty_label.setToolTip(
            "Standard uncertainty (qudt:standardUncertainty)"
        )
        layout.addWidget(self.uncertainty_label, 0)

        self.uncertainty_spinbox = QDoubleSpinBox()
        self.uncertainty_spinbox.setMinimum(0.0)
        self.uncertainty_spinbox.setMaximum(1e10)
        self.uncertainty_spinbox.setDecimals(6)
        self.uncertainty_spinbox.setSingleStep(0.01)
        self.uncertainty_spinbox.setValue(0.0)
        self.uncertainty_spinbox.setSpecialValueText("")  # blank when 0
        self.uncertainty_spinbox.setMinimumWidth(80)
        self.uncertainty_spinbox.setToolTip("Standard uncertainty")
        layout.addWidget(self.uncertainty_spinbox, 0)

        self.uncertainty_label.setVisible(self._show_uncertainty)
        self.uncertainty_spinbox.setVisible(self._show_uncertainty)

    def _populate_units(self) -> None:
        """
        Fill the unit combo from ``available_units``.

        Selects ``default_unit`` when found via direct URI match,
        ``is_default`` flag, or normalised URI match. Falls back to
        index 0 when no default is identified.
        """
        self.unit_combobox.clear()

        if not self.available_units:
            logger.warning("No available units to populate")
            self.unit_combobox.addItem("unit", "")
            return

        logger.debug(f"Populating {len(self.available_units)} units")
        logger.debug(f"  Default unit URI: {self.default_unit}")

        default_index = -1

        for i, unit_info in enumerate(self.available_units):
            try:
                symbol = unit_info.symbol
                uri = unit_info.uri

                self.unit_combobox.addItem(symbol, uri)
                tooltip = (
                    getattr(unit_info, "name", None)
                    or getattr(unit_info, "label", "")
                )
                self.unit_combobox.setItemData(
                    i, tooltip, Qt.ItemDataRole.ToolTipRole
                )

                if self.default_unit and uri == self.default_unit:
                    default_index = i
                    logger.debug(f" Found default by URI match at index {i}")
                elif hasattr(unit_info, "is_default") and unit_info.is_default:
                    default_index = i
                    logger.debug(f" Found default by is_default flag at index {i}")
                elif self.default_unit:
                    default_normalized = self._normalize_uri(self.default_unit)
                    uri_normalized = self._normalize_uri(uri)
                    if default_normalized == uri_normalized:
                        default_index = i
                        logger.debug(f" Found default by normalized match at index {i}")

            except Exception as e:
                logger.error(f"Error processing unit {i}: {e}", exc_info=True)

        if default_index >= 0:
            self.unit_combobox.setCurrentIndex(default_index)
            logger.debug(
                f"Set default unit to index {default_index}: "
                f"{self.unit_combobox.itemText(default_index)}"
            )
        elif self.unit_combobox.count() > 0:
            self.unit_combobox.setCurrentIndex(0)
            logger.debug(
                f"No default unit matched, selected first: "
                f"{self.unit_combobox.itemText(0)}"
            )

        logger.debug(f"Combobox populated with {self.unit_combobox.count()} items")

    @staticmethod
    def _normalize_uri(uri: str) -> str:
        """
        Resolve prefixed unit/quantity-kind URIs to full IRI form.

        Handles ``unit:MilliM`` → ``http://qudt.org/vocab/unit/MilliM``
        and ``qkdv:Length`` → ``http://qudt.org/vocab/quantitykind/Length``;
        passes through full URIs and unmatched prefixes unchanged.
        """
        if not uri:
            return ""
        uri = str(uri).strip().strip('"\'')

        if ":" in uri and not uri.startswith("http"):
            prefix, local = uri.split(":", 1)
            if prefix == "unit":
                uri = f"http://qudt.org/vocab/unit/{local}"
            elif prefix == "qkdv":
                uri = f"http://qudt.org/vocab/quantitykind/{local}"

        return uri

    def _connect_signals(self) -> None:
        """Wire spinbox / combo signals to the public Qt signals."""
        self.value_spinbox.valueChanged.connect(self.valueChanged.emit)
        self.value_spinbox.valueChanged.connect(self.dataChanged.emit)
        self.unit_combobox.currentTextChanged.connect(self.unitChanged.emit)
        self.unit_combobox.currentTextChanged.connect(self.dataChanged.emit)
        self.uncertainty_spinbox.valueChanged.connect(self.uncertaintyChanged.emit)
        self.uncertainty_spinbox.valueChanged.connect(self.dataChanged.emit)

    # ------------------------------------------------------------------
    # Value access
    # ------------------------------------------------------------------

    def getValue(self) -> float:
        """Return the numeric spinbox value."""
        return self.value_spinbox.value()

    def setValue(self, value: float) -> None:
        """Set the numeric spinbox value."""
        self.value_spinbox.setValue(value)

    def getUnit(self) -> str:
        """Return the currently selected unit URI (combo item data)."""
        return self.unit_combobox.currentData() or ""

    def getUnitSymbol(self) -> str:
        """Return the currently selected unit symbol (combo item text)."""
        return self.unit_combobox.currentText()

    def setUnit(self, unit_uri: str) -> None:
        """Select the combo entry whose stored URI equals ``unit_uri``."""
        for i in range(self.unit_combobox.count()):
            if self.unit_combobox.itemData(i) == unit_uri:
                self.unit_combobox.setCurrentIndex(i)
                break

    def setUnitBySymbol(self, unit_symbol: str) -> None:
        """Select the combo entry whose displayed symbol equals ``unit_symbol``."""
        for i in range(self.unit_combobox.count()):
            if self.unit_combobox.itemText(i) == unit_symbol:
                self.unit_combobox.setCurrentIndex(i)
                break

    def getData(self) -> dict[str, Any]:
        """
        Return the canonical ``qudt:QuantityValue`` dict.

        Returns
        -------
        dict
            Keys: ``value`` (float), ``unit`` (URI), ``unit_symbol`` (str),
            ``quantity_kind`` (URI or None), ``pattern`` (always
            ``"quantity_value"``), ``uncertainty`` (float or None — set
            only when uncertainty controls are visible AND the value is
            non-zero).
        """
        data: dict[str, Any] = {
            "value": self.getValue(),
            "unit": self.getUnit(),
            "unit_symbol": self.getUnitSymbol(),
            "quantity_kind": self.quantity_kind,
            "pattern": "quantity_value",
        }
        if self._show_uncertainty:
            unc = self.uncertainty_spinbox.value()
            data["uncertainty"] = unc if unc > 0 else None
        else:
            data["uncertainty"] = None
        return data

    def setData(self, data: dict[str, Any]) -> None:
        """
        Restore widget state from a QV-shaped dict.

        Parameters
        ----------
        data : dict
            Must contain ``value`` and one of ``unit`` / ``unit_symbol``.
            ``uncertainty`` is applied only when present and non-None.
        """
        if "value" in data:
            self.setValue(data["value"])
        if "unit" in data:
            self.setUnit(data["unit"])
        elif "unit_symbol" in data:
            self.setUnitBySymbol(data["unit_symbol"])
        if "uncertainty" in data and data["uncertainty"] is not None:
            self.uncertainty_spinbox.setValue(float(data["uncertainty"]))

    def clear(self) -> None:
        """Reset both spinboxes to 0 and select the first unit."""
        self.value_spinbox.setValue(0.0)
        self.uncertainty_spinbox.setValue(0.0)
        if self.unit_combobox.count() > 0:
            self.unit_combobox.setCurrentIndex(0)

    # ------------------------------------------------------------------
    # Range / read-only / visibility
    # ------------------------------------------------------------------

    def setMinimum(self, minimum: float) -> None:
        """Set the value spinbox minimum."""
        self.value_spinbox.setMinimum(minimum)

    def setMaximum(self, maximum: float) -> None:
        """Set the value spinbox maximum."""
        self.value_spinbox.setMaximum(maximum)

    def setRange(self, minimum: float, maximum: float) -> None:
        """Set both ends of the value spinbox range."""
        self.value_spinbox.setMinimum(minimum)
        self.value_spinbox.setMaximum(maximum)

    def setDecimals(self, decimals: int) -> None:
        """Set the number of decimal places shown in the value spinbox."""
        self.value_spinbox.setDecimals(decimals)

    def setSingleStep(self, step: float) -> None:
        """Set the value spinbox step size."""
        self.value_spinbox.setSingleStep(step)

    def setReadOnly(self, readonly: bool) -> None:
        """
        Cascade read-only mode to every sub-widget.

        Parameters
        ----------
        readonly : bool
            When ``True``, the numeric spinbox and uncertainty spinbox
            become read-only and the unit combo is disabled. The
            dependency and calculation engines can still update the
            widget programmatically via :meth:`setData` / :meth:`setValue`
            / :meth:`setUnit`, which is why this is a ``setReadOnly``
            cascade rather than a ``setEnabled`` toggle of the wrapper.

        Notes
        -----
        Exposing this method lets
        :meth:`dynamat.gui.core.widget_factory.WidgetFactory._apply_common_properties`
        honour ``is_read_only`` on measurement properties uniformly with
        every other widget type — the factory's ``hasattr`` probe no
        longer falls through to the "doesn't support read-only mode
        directly" warning for ``QuantityValueWidget``.
        """
        self.value_spinbox.setReadOnly(readonly)
        self.unit_combobox.setEnabled(not readonly)
        self.uncertainty_spinbox.setReadOnly(readonly)

    def isReadOnly(self) -> bool:
        """Return whether the value spinbox is in read-only mode."""
        return self.value_spinbox.isReadOnly()

    def setShowUncertainty(self, show: bool) -> None:
        """Show or hide the ± uncertainty controls at runtime."""
        self._show_uncertainty = show
        self.uncertainty_label.setVisible(show)
        self.uncertainty_spinbox.setVisible(show)

    def setEnabled(self, enabled: bool) -> None:
        """Enable or disable all three sub-widgets together."""
        super().setEnabled(enabled)
        self.value_spinbox.setEnabled(enabled)
        self.unit_combobox.setEnabled(enabled)
        self.uncertainty_spinbox.setEnabled(enabled)
