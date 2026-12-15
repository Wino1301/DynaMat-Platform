"""Names, units and error texts for the shot predictor's widgets.

Role
----
The small conversions between what the planner works with (URIs, SI units,
exceptions) and what the user reads.

Ontology Terms
--------------
- ``gui:hasDisplayName`` — property names in error texts

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.planning` — raises the errors named here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from PyQt6.QtWidgets import QComboBox, QTableWidgetItem
from rdflib import Namespace, URIRef

from dynamat.mechanical.shpb.planning import MissingCatalogValue

from ..strength_model_calibration._table_items import NumericTableItem

_DYN = Namespace("https://dynamat.utep.edu/ontology#")
_GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")


def instance_items(om: Any, class_uri: str) -> list[tuple[str, str]]:
    """Return ``(label, URI)`` of a class's individuals, by label."""
    found = om.domain_queries.get_instances_of_class(class_uri, include_subclasses=True)
    items = [(row.get("label") or row.get("name")
              or om.namespace_manager.extract_local_name(row["uri"]), row["uri"])
             for row in found]
    return sorted(items, key=lambda item: item[0].lower())


def describe_error(om: Any, error: Exception) -> str:
    """Return *error* as a sentence for the user."""
    if isinstance(error, MissingCatalogValue):
        uri = URIRef(om.namespace_manager.resolve_prefixed_uri(error.uri))
        names = [str(om.graph.value(_DYN[name], _GUI.hasDisplayName) or name)
                 for name in error.properties]
        return (f"{om.namespace_manager.extract_local_name(str(uri))} has no "
                f"{', '.join(names)} on record.")
    if isinstance(error, ValueError):
        text = str(error)
        return text[:1].upper() + text[1:] + ("" if text.endswith(".") else ".")
    return f"Unexpected error, see the log: {type(error).__name__}: {error}"


class Units:
    """Display units to SI and back, through the ontology's unit converter."""

    def __init__(self, om: Any) -> None:
        self._om = om           # a reload replaces ``om.domain_queries``

    def si(self, value: float, unit: str) -> float:
        """Return *value* of *unit* in SI."""
        return self._om.domain_queries.convert_value_to_si(value, unit)

    def show(self, value: float | None, unit: str) -> float | None:
        """Return an SI *value* in *unit*; ``None`` stays ``None``."""
        if value is None:
            return None
        return self._om.domain_queries.convert_si_to_unit(value, unit)


def fill_combo(combo: QComboBox, items: Iterable[tuple[str, Any]]) -> bool:
    """Replace a combo's items, silently, and keep its choice if still there.

    Returns
    -------
    bool
        Whether the choice is the same as before.
    """
    before = combo.currentData()
    combo.blockSignals(True)
    combo.clear()
    for label, data in items:
        combo.addItem(label, data)
    kept = next((i for i in range(combo.count()) if combo.itemData(i) == before), -1)
    if kept >= 0:
        combo.setCurrentIndex(kept)
    combo.blockSignals(False)
    return combo.currentData() == before


def number_item(value: float | None, digits: int = 0, sign: bool = False) -> QTableWidgetItem:
    """Return a table cell that sorts by its number; a dash without one."""
    if value is None or math.isnan(value):
        return NumericTableItem("—", None)
    return NumericTableItem(f"{value:{'+' if sign else ''}.{digits}f}", float(value))
