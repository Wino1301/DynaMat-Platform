"""
Qt implementation of the form-rule scenario driver.

Role
----
Replays scenario actions against a real form built by
:class:`~dynamat.gui.builders.ontology_form_builder.OntologyFormBuilder`
(whose :class:`~dynamat.gui.dependencies.DependencyManager` loads the
shipped ``gui_*_rules.ttl``), letting cascades run through Qt signal
re-entry exactly as in the application, then reads the settled widget
state back into a driver-agnostic :class:`Outcome`.  This is the
reference side of the Qt / headless parity baseline.

Ontology Terms
--------------
- ``gui:Constraint`` -- loaded by the builder's ``DependencyManager``;
  the governed field set comes from its ``constraints_by_trigger``.
- ``gui:targetWidget`` -- read back through the
  ``PropertyDisplayWidget`` the manager inserts.
- ``qudt:QuantityValue`` -- ``QuantityValueWidget`` state normalised to
  ``{'value', 'unit', 'uncertainty', 'source'}``.

Related Modules
---------------
- ``rule_scenario_spec`` -- the protocol and data shapes implemented
  here.
- :mod:`dynamat.gui.dependencies.widget_values` -- the extract / set
  dispatch the manager itself uses; values here are read with plain
  widget accessors so the driver does not depend on the code under test
  for its own observations.

Notes
-----
A ``set`` or ``clear`` on a disabled or hidden widget raises
``AssertionError``: a user cannot edit a field a population rule locked
or a visibility rule hid, so a scenario that tries is wrong, not a
pinned outcome.  ``load`` is not gated (it is the programmatic record
path).  ``QApplication.processEvents`` runs after
every action; the manager's connections are direct, so cascades have
already finished by then and the call only flushes deferred work.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDoubleSpinBox,
    QLineEdit,
    QListWidget,
    QSpinBox,
    QTextEdit,
    QWidget,
)

from dynamat.gui.builders.ontology_form_builder import OntologyFormBuilder
from dynamat.gui.widgets.base.quantity_value_widget import QuantityValueWidget
from dynamat.gui.widgets.base.specimen_id_widget import SpecimenIDWidget

from rule_scenario_spec import Action, Outcome, expand, governed_fields


class QtRuleDriver:
    """
    Drive the real Qt form path for scenario replay.

    One driver owns one :class:`OntologyFormBuilder`; every
    :meth:`apply` builds a fresh form, so scenarios never share widget
    state.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology (the scenario conftest's isolated manager).
    register_widget : callable
        Called with each built form so the test harness owns its
        lifetime (``qtbot.addWidget``).

    Attributes
    ----------
    name : str
        Registry key, ``"qt"``.
    builder : OntologyFormBuilder
        Builder whose ``dependency_manager`` wires each form.
    """

    name = "qt"

    def __init__(self, ontology_manager: Any, register_widget: Any) -> None:
        self._om = ontology_manager
        self._register = register_widget
        self.builder = OntologyFormBuilder(ontology_manager)
        assert self.builder.dependency_manager is not None, "constraints not loaded"

    # ------------------------------------------------------------------
    # Protocol
    # ------------------------------------------------------------------

    def apply(self, form_class: str, actions: list[Action]) -> Outcome:
        """Build *form_class*, replay *actions*, return the settled outcome.

        Parameters
        ----------
        form_class : str
            Prefixed or full class URI.
        actions : list of Action
            User actions in order.

        Returns
        -------
        Outcome
            State of every governed field after the last action.
        """
        form = self.builder.build_form(expand(form_class))
        self._register(form)
        dm = self.builder.dependency_manager
        assert dm.active_form is form, "form did not bind to the dependency manager"
        for action in actions:
            self._replay(form, action)
            QApplication.processEvents()
        return self._observe(form, dm)

    # ------------------------------------------------------------------
    # Action replay
    # ------------------------------------------------------------------

    def _widget(self, form: QWidget, field: str) -> QWidget:
        uri = expand(field)
        assert uri in form.form_fields, f"{field} is not on the form"
        return form.form_fields[uri].widget

    def _replay(self, form: QWidget, action: Action) -> None:
        if action["op"] == "load":
            data = {expand(k): self._load_value(v) for k, v in action["value"].items()}
            self.builder.set_form_data(form, data)
            return
        widget = self._widget(form, action["field"])
        assert widget.isEnabled(), f"{action['field']} is read-only; a user cannot edit it"
        assert not widget.isHidden(), f"{action['field']} is hidden; a user cannot edit it"
        if action["op"] == "clear":
            self._clear(widget)
        else:
            self._set(widget, action["field"], action["value"])

    @staticmethod
    def _load_value(value: Any) -> Any:
        if isinstance(value, list):
            return [expand(v) for v in value]
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        return expand(value)

    @staticmethod
    def _clear(widget: QWidget) -> None:
        if isinstance(widget, QComboBox):
            widget.setCurrentIndex(widget.findData(""))
        elif isinstance(widget, QListWidget):
            widget.clearSelection()
        elif isinstance(widget, QuantityValueWidget):
            widget.setValue(0.0)
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.setValue(0)
        elif isinstance(widget, QCheckBox):
            widget.setChecked(False)
        else:
            raise AssertionError(f"no clear gesture for {type(widget).__name__}")

    @staticmethod
    def _set(widget: QWidget, field: str, value: Any) -> None:
        if isinstance(widget, QComboBox):
            index = widget.findData(expand(value))
            assert index >= 0, f"{value} is not an option of {field}"
            widget.setCurrentIndex(index)
        elif isinstance(widget, QListWidget):
            wanted = {expand(v) for v in value}
            for i in range(widget.count()):
                item = widget.item(i)
                item.setSelected(item.data(Qt.ItemDataRole.UserRole) in wanted)
            missing = wanted - {
                widget.item(i).data(Qt.ItemDataRole.UserRole) for i in range(widget.count())
            }
            assert not missing, f"{sorted(missing)} not options of {field}"
        elif isinstance(widget, QuantityValueWidget):
            if isinstance(value, dict):
                # Unit first, as a user picks the unit then types.
                if "unit" in value:
                    widget.setUnit(expand(value["unit"]))
                if "uncertainty" in value:
                    widget.uncertainty_spinbox.setValue(value["uncertainty"])
                widget.setValue(value["value"])
            else:
                widget.setValue(value)
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.setValue(value)
        elif isinstance(widget, QCheckBox):
            widget.setChecked(bool(value))
        else:
            raise AssertionError(f"no set gesture for {type(widget).__name__} ({field})")

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _observe(self, form: QWidget, dm: Any) -> Outcome:
        constraints = list({
            c.uri: c for cs in dm.constraints_by_trigger.values() for c in cs
        }.values())
        groups = governed_fields(constraints)
        fields = form.form_fields

        visible = frozenset(
            f for f in groups["visibility"] if f in fields and not fields[f].widget.isHidden()
        )
        hidden = frozenset(
            f for f in groups["visibility"] if f in fields and fields[f].widget.isHidden()
        )
        absent = frozenset(f for f in groups["visibility"] | groups["value"] if f not in fields)

        values = {f: self._read(fields[f].widget) for f in groups["value"] if f in fields}
        disabled = frozenset(
            f for f in groups["visibility"] | groups["value"]
            if f in fields and not fields[f].widget.isEnabled()
        )
        options = {
            f: frozenset(
                (fields[f].widget.itemData(i) or None) for i in range(fields[f].widget.count())
            )
            for f in groups["options"]
            if f in fields and isinstance(fields[f].widget, QComboBox)
        }
        display = {uri: dict(w.getData()) for uri, w in dm.property_display_widgets.items()}
        return {
            "visible": visible,
            "hidden": hidden,
            "absent": absent,
            "values": values,
            "disabled": disabled,
            "options": options,
            "display": display,
            "errors": list(dm.get_statistics()["errors"]["recent_errors"]),
        }

    @staticmethod
    def _read(widget: QWidget) -> Any:
        if isinstance(widget, QComboBox):
            return widget.currentData() or None
        if isinstance(widget, QListWidget):
            return sorted(
                str(item.data(Qt.ItemDataRole.UserRole)) for item in widget.selectedItems()
            )
        if isinstance(widget, QuantityValueWidget):
            data = widget.getData()
            return {
                "value": data.get("value"),
                "unit": data.get("unit"),
                "uncertainty": data.get("uncertainty"),
                "source": data.get("source"),
            }
        if isinstance(widget, SpecimenIDWidget):
            return widget.getData()
        if isinstance(widget, QCheckBox):
            return widget.isChecked()
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            return widget.value()
        if isinstance(widget, QDateEdit):
            return widget.date().toString(Qt.DateFormat.ISODate)
        if isinstance(widget, QLineEdit):
            return widget.text()
        if isinstance(widget, QTextEdit):
            return widget.toPlainText()
        return repr(widget)
