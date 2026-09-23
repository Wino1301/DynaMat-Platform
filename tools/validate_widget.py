"""
Show which widget the factory builds for one property and check it against the ontology.

Role
----
Diagnostic CLI for "why does this field render as X?".  Loads the
class's form metadata, builds the property's widget through
:meth:`WidgetFactory.create_widget`, and reads the factory's per-build
ledger (:attr:`WidgetFactory.last_build`, a
:class:`~dynamat.gui.core.widget_ledger.WidgetBuildReport`) for the
decision: the widget type the ontology *requested*, the
:func:`~dynamat.gui.core.widget_factory.resolve_widget_type` branch
that chose it, and the type and class the factory actually *created*.
A requested/created mismatch fails the check.  It then checks the
widget's initial value, runs the measurement-widget checks from
:mod:`tools.validators.unit_value_widget_validator` for ``unit_value``
widgets, and lists the GUI constraints that trigger on, show / hide,
calculate, generate, or filter the property.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — range of the measurement properties that
  request a ``unit_value`` widget (``QuantityValueWidget``).
- ``dyn:Specimen`` / ``dyn:hasOriginalLength`` — the examples below;
  any class / property pair with form annotations works.

Related Modules
---------------
- :mod:`dynamat.gui.core.widget_factory` — builds the widget and fills
  the ledger this tool reads.
- :mod:`dynamat.gui.core.widget_ledger` — :class:`WidgetBuildRecord`
  (``requested_type``, ``decision_path``, ``created_type``,
  ``created_class``, ``is_mismatch``, ``message``, ``population``).
- :mod:`dynamat.gui.dependencies.constraint_manager` — source of the
  constraint analysis.
- :mod:`tools.validators.unit_value_widget_validator` — measurement
  widget checks.

Usage
-----
Run from the repository root with ``src`` and the root on the path::

    PYTHONPATH="src;." python tools/validate_widget.py dyn:hasOriginalLength --class dyn:Specimen
    PYTHONPATH="src;." python tools/validate_widget.py dyn:hasMaterial --class dyn:Specimen --verbose
    PYTHONPATH="src;." python tools/validate_widget.py dyn:hasMatrixMaterial --class dyn:Specimen --show-constraints
    PYTHONPATH="src;." python tools/validate_widget.py dyn:hasOriginalDiameter --class dyn:Specimen --json

Exit status is 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDateEdit, QDoubleSpinBox, QLabel,
    QLineEdit, QListWidget, QSpinBox,
)

from dynamat.gui.core import WidgetFactory
from dynamat.gui.dependencies import ConstraintManager
from dynamat.ontology import OntologyManager, PropertyMetadata
from tools.validators import validate_unit_value_widget


def print_section(title: str) -> None:
    """Print a section header."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def print_subsection(title: str) -> None:
    """Print a subsection header."""
    print("\n" + "-" * 70)
    print(title)
    print("-" * 70)


def print_result(passed: bool, message: str) -> None:
    """Print a PASS / FAIL line."""
    status = "PASS" if passed else "FAIL"
    print(f"{status}: {message}")


def print_info(label: str, value: Any) -> None:
    """Print an indented label / value line."""
    print(f"  {label}: {value}")


def get_widget_initial_value(widget: Any) -> str:
    """
    Describe a widget's initial value for display.

    Parameters
    ----------
    widget : QWidget
        The widget the factory built.

    Returns
    -------
    str
        Human-readable description of the current value.
    """
    try:
        if isinstance(widget, QComboBox):
            return (
                f"'{widget.currentText()}' (data: {widget.currentData()}, "
                f"{widget.count()} items)"
            )
        if isinstance(widget, QListWidget):
            return f"({len(widget.selectedItems())} selected, {widget.count()} total items)"
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            return str(widget.value())
        if isinstance(widget, (QLineEdit, QLabel)):
            text = widget.text()
            return f"'{text}'" if text else "(empty)"
        if isinstance(widget, QCheckBox):
            return "checked" if widget.isChecked() else "unchecked"
        if isinstance(widget, QDateEdit):
            return widget.date().toString("yyyy-MM-dd")
        return f"(no value display for {type(widget).__name__})"
    except Exception as e:
        return f"(error reading value: {e})"


def validate_initial_value(widget: Any, prop: PropertyMetadata) -> tuple[bool, str]:
    """
    Check that a freshly built widget starts in its empty state.

    Parameters
    ----------
    widget : QWidget
        The widget the factory built.
    prop : PropertyMetadata
        Metadata of the property the widget was built for.

    Returns
    -------
    tuple of (bool, str)
        ``(passed, message)``.
    """
    try:
        if isinstance(widget, QComboBox):
            # A non-required combo must offer an empty "(Select...)" entry.
            if not prop.is_required:
                first_text = widget.itemText(0) if widget.count() > 0 else ""
                if first_text != "(Select...)":
                    return False, f"Non-required combo should start with '(Select...)' but has '{first_text}'"
                if widget.itemData(0) != "":
                    return False, f"First item data should be empty string, got: {widget.itemData(0)}"
            return True, "Combo initialized correctly"

        if isinstance(widget, QListWidget):
            selected_count = len(widget.selectedItems())
            if selected_count != 0:
                return False, f"QListWidget should have no selections initially, got {selected_count}"
            if widget.count() == 0:
                return False, "QListWidget should have items populated from ontology"
            return True, f"QListWidget initialized correctly with {widget.count()} items"

        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            initial = widget.value()
            if initial != 0:
                return False, f"Spinbox should initialize to 0, got {initial}"
            return True, "Spinbox initialized to 0"

        if isinstance(widget, QLineEdit):
            text = widget.text()
            if text != "":
                return False, f"LineEdit should be empty, got '{text}'"
            return True, "LineEdit is empty"

        if isinstance(widget, QCheckBox):
            if widget.isChecked():
                return False, "Checkbox should be unchecked initially"
            return True, "Checkbox is unchecked"

        if isinstance(widget, QLabel):
            text = widget.text()
            if text != "":
                return False, f"Label should be empty, got '{text}'"
            return True, "Label is empty"

        if isinstance(widget, QDateEdit):
            # Date widgets initialize to the current date.
            return True, f"Date initialized to {widget.date().toString('yyyy-MM-dd')}"

        return True, f"No initial value check for {type(widget).__name__}"

    except Exception as e:
        return False, f"Error validating initial value: {e}"


def validate_widget_for_property(
    property_uri: str,
    class_uri: str,
    verbose: bool = False,
    show_constraints: bool = False,
    json_output: bool = False,
) -> bool:
    """
    Build the widget for one property of one class and check it.

    Parameters
    ----------
    property_uri : str
        Property URI, prefixed (``dyn:hasOriginalLength``) or full.
    class_uri : str
        Class URI whose form metadata supplies the property, prefixed
        (``dyn:Specimen``) or full.
    verbose : bool, optional
        Print descriptions, compatible units, constraint details, and a
        traceback on failure.
    show_constraints : bool, optional
        Print the constraints affecting the property.
    json_output : bool, optional
        Print one JSON document instead of the text report.

    Returns
    -------
    bool
        True when the created widget type matches the requested type,
        the initial value check passes, and (for ``unit_value``
        widgets) the measurement-widget checks pass.
    """
    if not json_output:
        print_section(f"Widget Validation - {property_uri}")

    try:
        ontology_manager = OntologyManager()
        constraint_manager = ConstraintManager()
        resolve = ontology_manager.namespace_manager.resolve_prefixed_uri
        full_property_uri = str(resolve(property_uri))
        full_class_uri = str(resolve(class_uri))

        if not json_output:
            print_info("Target class", class_uri)
            print("\nLoading property metadata...")
        class_metadata = ontology_manager.get_class_metadata_for_form(full_class_uri)

        property_metadata = next(
            (prop for prop in class_metadata.properties if prop.uri == full_property_uri),
            None,
        )
        if property_metadata is None:
            message = f"Property {property_uri} not found in the form metadata of {class_uri}"
            if json_output:
                print(json.dumps({"error": message}, indent=2))
            else:
                print_result(False, message)
            return False

        if not json_output:
            print_result(True, "Property metadata loaded")

            print_subsection("Property Metadata")
            print_info("URI", property_metadata.uri)
            print_info("Name", property_metadata.name)
            print_info("Display Name", property_metadata.display_name)
            print_info("Data Type", property_metadata.data_type)
            print_info("Form Group", property_metadata.form_group)
            print_info("Display Order", property_metadata.display_order)
            print_info("Is Required", property_metadata.is_required)
            print_info("Is Functional", property_metadata.is_functional)
            print_info("Is Read-only", property_metadata.is_read_only)

            if verbose:
                print_info("Description", property_metadata.description)
                if property_metadata.range_class:
                    print_info("Range Class", property_metadata.range_class)
                if property_metadata.valid_values:
                    print_info("Valid Values", property_metadata.valid_values)

            if property_metadata.is_measurement_property:
                print_subsection("Measurement Configuration")
                print_info("Quantity Kind", property_metadata.quantity_kind)
                print_info("Default Unit", property_metadata.default_unit)
                if verbose and property_metadata.compatible_units:
                    print(f"  Compatible Units ({len(property_metadata.compatible_units)}):")
                    for unit_info in property_metadata.compatible_units[:5]:
                        print(f"    - {unit_info.name} ({unit_info.symbol})")
                    if len(property_metadata.compatible_units) > 5:
                        print(f"    ... and {len(property_metadata.compatible_units) - 5} more")

            if property_metadata.min_value is not None or property_metadata.max_value is not None:
                print_subsection("Property Constraints")
                if property_metadata.min_value is not None:
                    print_info("Min Value", property_metadata.min_value)
                if property_metadata.max_value is not None:
                    print_info("Max Value", property_metadata.max_value)
                if property_metadata.max_length:
                    print_info("Max Length", property_metadata.max_length)
                if property_metadata.pattern:
                    print_info("Pattern", property_metadata.pattern)

            print_subsection("Widget Creation (requested -> created)")

        # Widget creation needs a QApplication.
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)

        # A top-level create_widget call is its own one-record build, so
        # last_build.records[0] is this property's requested-vs-created record.
        widget_factory = WidgetFactory(ontology_manager)
        widget = widget_factory.create_widget(property_metadata)
        record = widget_factory.last_build.records[0]
        type_matches = not record.is_mismatch

        if not json_output:
            print_info("Requested Type", record.requested_type)
            print_info("Decision Path", record.decision_path)
            print_info("Created Type", record.created_type)
            print_info("Created Class", record.created_class)
            if record.population is not None:
                print_info("Instance Query", record.population)
            if record.message:
                print_info("Message", record.message)
            if type_matches:
                print_result(True, f"Created type matches requested type ({record.created_type})")
            elif record.is_error:
                print_result(False, f"Widget creation failed; an error label was built instead ({record.message})")
            else:
                print_result(
                    False,
                    f"Widget type mismatch: requested {record.requested_type}, "
                    f"created {record.created_type} ({record.created_class})",
                )

        # Measurement-widget checks for unit_value (QuantityValueWidget).
        unit_widget_passed = True
        if record.created_type == "unit_value":
            unit_widget_passed, unit_widget_details = validate_unit_value_widget(
                widget, property_metadata, verbose
            )
            if not json_output:
                print_subsection("QuantityValueWidget Detailed Validation")
                spinbox_info = unit_widget_details.get('value_spinbox_info', {})
                combobox_info = unit_widget_details.get('unit_combobox_info', {})
                print_info("Value Spinbox", f"value={spinbox_info.get('value', 'N/A')}")
                print_info(
                    "Unit Combobox",
                    f"count={combobox_info.get('count', 'N/A')}, "
                    f"current={combobox_info.get('current_text', 'N/A')}",
                )
                print("\nValidation Checks:")
                for check_name, passed in unit_widget_details.get('validation_checks', {}).items():
                    print(f"  {'PASS' if passed else 'FAIL'}: {check_name}")
                if unit_widget_details.get('errors'):
                    print("\nErrors:")
                    for error in unit_widget_details['errors']:
                        print(f"  - {error}")
                if unit_widget_details.get('warnings'):
                    print("\nWarnings:")
                    for warning in unit_widget_details['warnings']:
                        print(f"  - {warning}")
                print_result(
                    unit_widget_passed,
                    "QuantityValueWidget validation "
                    + ("passed" if unit_widget_passed else "failed"),
                )

        value_passed, value_message = validate_initial_value(widget, property_metadata)

        if not json_output:
            print_subsection("Initial Value Validation")
            print_info("Initial Value", get_widget_initial_value(widget))
            print_result(value_passed, value_message)

            print_subsection("Widget Properties")
            print_info("Enabled", widget.isEnabled())
            print_info("Visible", widget.isVisible())
            print_info("Minimum Width", widget.minimumWidth())

            if property_metadata.is_read_only:
                print_info("Read-only Mode", "Expected: True")
                # QLabel widgets are always enabled, so skip the check for labels.
                if isinstance(widget, QLabel):
                    print_result(True, "Label widget for read-only display")
                elif not widget.isEnabled():
                    print_result(True, "Widget is disabled for read-only")
                else:
                    print_result(False, "Read-only widget should be disabled")

            print_subsection("Constraint Analysis")
        all_constraints = constraint_manager.get_constraints_for_class(full_class_uri)

        # Constraints that trigger on this property
        triggered_by_this = [c for c in all_constraints if full_property_uri in c.triggers]
        if not json_output:
            print_info("Constraints triggered by this field", len(triggered_by_this))

        # Constraints that show / hide this property
        affects_visibility = []
        for c in all_constraints:
            if not c.has_visibility_ops():
                continue
            if c.show_fields and full_property_uri in c.show_fields:
                affects_visibility.append((c, 'show'))
            if c.hide_fields and full_property_uri in c.hide_fields:
                affects_visibility.append((c, 'hide'))

        # Constraints that calculate / generate this property
        calculation_constraints = [
            c for c in all_constraints
            if c.has_calculation_op() and c.calculation_target == full_property_uri
        ]
        generation_constraints = [
            c for c in all_constraints
            if c.has_generation_op() and c.generation_target == full_property_uri
        ]

        # Constraints where this property is an input
        used_as_input = []
        for c in all_constraints:
            if c.calculation_inputs and full_property_uri in c.calculation_inputs:
                used_as_input.append((c, 'calculation'))
            if c.generation_inputs and full_property_uri in c.generation_inputs:
                used_as_input.append((c, 'generation'))

        # Filtering constraints that apply to this field
        filter_constraints = [
            c for c in all_constraints
            if c.has_filter_op() and c.apply_to_fields and full_property_uri in c.apply_to_fields
        ]

        if not json_output:
            print_info("Constraints affecting visibility", len(affects_visibility))
            print_info("Constraints that calculate this field", len(calculation_constraints))
            print_info("Constraints that generate this field", len(generation_constraints))
            print_info("Constraints using this as input", len(used_as_input))
            print_info("Filter constraints applying to this field", len(filter_constraints))

        if (show_constraints or verbose) and not json_output:
            if triggered_by_this:
                print("\n  Constraints triggered by this field:")
                for c in triggered_by_this:
                    print(f"    - {c.label} (priority {c.priority})")
                    if verbose:
                        print(f"      URI: {c.uri}")
                        print(f"      When: {c.when_values}")
                        ops = []
                        if c.has_visibility_ops():
                            ops.append("visibility")
                        if c.has_calculation_op():
                            ops.append("calculation")
                        if c.has_generation_op():
                            ops.append("generation")
                        if c.has_filter_op():
                            ops.append("filtering")
                        print(f"      Operations: {', '.join(ops)}")

            if affects_visibility:
                print("\n  Constraints affecting visibility:")
                for c, action in affects_visibility:
                    print(f"    - {c.label} ({action}s field)")
                    if verbose:
                        print(f"      Triggers: {c.triggers}")
                        print(f"      When: {c.when_values}")

            if calculation_constraints:
                print("\n  Constraints calculating this field:")
                for c in calculation_constraints:
                    print(f"    - {c.label}")
                    if verbose:
                        print(f"      Function: {c.calculation_function}")
                        print(f"      Inputs: {c.calculation_inputs}")

            if generation_constraints:
                print("\n  Constraints generating this field:")
                for c in generation_constraints:
                    print(f"    - {c.label}")
                    if verbose:
                        print(f"      Template: {c.generation_template}")
                        print(f"      Inputs: {c.generation_inputs}")

            if used_as_input:
                print("\n  Used as input in constraints:")
                for c, op_type in used_as_input:
                    print(f"    - {c.label} ({op_type})")

            if filter_constraints:
                print("\n  Filter constraints applying to this field:")
                for c in filter_constraints:
                    print(f"    - {c.label}")
                    if verbose:
                        if c.exclude_classes:
                            print(f"      Excludes: {c.exclude_classes}")
                        if c.filter_by_classes:
                            print(f"      Filters by: {c.filter_by_classes}")

        checks_passed = type_matches and value_passed and unit_widget_passed

        if json_output:
            json_data = {
                "property_uri": full_property_uri,
                "class_uri": full_class_uri,
                "property_metadata": {
                    "name": property_metadata.name,
                    "display_name": property_metadata.display_name,
                    "data_type": property_metadata.data_type,
                    "form_group": property_metadata.form_group,
                    "display_order": property_metadata.display_order,
                    "is_required": property_metadata.is_required,
                    "is_functional": property_metadata.is_functional,
                    "is_read_only": property_metadata.is_read_only,
                    "is_measurement_property": property_metadata.is_measurement_property,
                },
                "widget": {
                    "requested_type": record.requested_type,
                    "decision_path": record.decision_path,
                    "created_type": record.created_type,
                    "created_class": record.created_class,
                    "is_mismatch": record.is_mismatch,
                    "is_error": record.is_error,
                    "message": record.message,
                    "population": record.population,
                },
                "constraints": {
                    "triggered_by_this": len(triggered_by_this),
                    "affects_visibility": len(affects_visibility),
                    "calculates_this": len(calculation_constraints),
                    "generates_this": len(generation_constraints),
                    "uses_as_input": len(used_as_input),
                    "filter_constraints": len(filter_constraints),
                },
                "validation": {
                    "type_matches": type_matches,
                    "initial_value_passed": value_passed,
                    "unit_value_widget_passed": unit_widget_passed,
                    "passed": checks_passed,
                },
            }

            if property_metadata.is_measurement_property:
                json_data["property_metadata"]["quantity_kind"] = property_metadata.quantity_kind
                json_data["property_metadata"]["default_unit"] = property_metadata.default_unit
                json_data["property_metadata"]["compatible_units_count"] = len(
                    property_metadata.compatible_units or []
                )

            print(json.dumps(json_data, indent=2))
            return checks_passed

        print_subsection("Validation Summary")
        if checks_passed:
            print_result(True, "All validation checks passed")
        else:
            print_result(False, "Some validation checks failed")

        return checks_passed

    except Exception as e:
        if json_output:
            print(json.dumps({"error": str(e)}, indent=2))
            return False

        print_result(False, f"Validation failed with error: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        return False


def main() -> None:
    """Parse arguments, run the validation, and exit 0 on pass / 1 on fail."""
    parser = argparse.ArgumentParser(
        description='Show which widget the factory builds for a property and check it',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tools/validate_widget.py dyn:hasOriginalLength --class dyn:Specimen
  python tools/validate_widget.py dyn:hasMaterial --class dyn:Specimen --verbose
  python tools/validate_widget.py dyn:hasMatrixMaterial --class dyn:Specimen --show-constraints
  python tools/validate_widget.py dyn:hasOriginalDiameter --class dyn:Specimen --json
        """,
    )

    parser.add_argument(
        'property_uri',
        help='Property URI to validate (e.g., dyn:hasOriginalDiameter)',
    )
    parser.add_argument(
        '--class', '-c',
        dest='class_uri',
        required=True,
        help='Class URI (e.g., dyn:Specimen) [REQUIRED]',
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Show detailed output for debugging',
    )
    parser.add_argument(
        '--show-constraints',
        action='store_true',
        help='Show detailed constraint information',
    )
    parser.add_argument(
        '--json',
        action='store_true',
        help='Output property metadata and validation results in JSON format',
    )

    args = parser.parse_args()

    passed = validate_widget_for_property(
        property_uri=args.property_uri,
        class_uri=args.class_uri,
        verbose=args.verbose,
        show_constraints=args.show_constraints,
        json_output=args.json,
    )

    if not args.json:
        print("\n" + "=" * 70)
        print("VALIDATION PASSED" if passed else "VALIDATION FAILED")
        print("=" * 70)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
