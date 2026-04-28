"""
DynaMat Platform - Dependency Manager

Manages form widget dependencies using TTL-based constraints. Acts as the main
orchestrator that connects form widgets to constraints defined in TTL files,
handling signal connections, constraint evaluation, and operation execution.

Key responsibilities:
- Connect Qt widget signals to constraint triggers
- Evaluate constraint conditions when trigger values change
- Execute operations (visibility, calculation, generation, population, filtering)
- Track statistics for debugging and testing

Example:
    >>> from dynamat.gui.dependencies import DependencyManager
    >>> dep_manager = DependencyManager(ontology_manager, constraint_dir)
    >>> dep_manager.setup_dependencies(form_widget, "dyn:Specimen")
"""

import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from PyQt6.QtWidgets import QComboBox, QGroupBox, QScrollArea, QWidget

from ...ontology import NamespaceManager, OntologyManager
from . import condition_evaluator, widget_values
from .calculation_engine import CalculationEngine
from .constraint_manager import Constraint, ConstraintManager, TriggerLogic
from .generation_engine import GenerationEngine

logger = logging.getLogger(__name__)

# Bounded buffer for the last-N constraint-evaluation errors (read via
# ``get_statistics()['errors']``).  Pattern mirrors widget_factory's
# ``_RECENT_ERRORS_WINDOW`` (commit 673e94a).
_RECENT_ERRORS_WINDOW = 10


class DependencyManager:
    """
    Manages form widget dependencies using TTL-based constraint definitions.

    Coordinates constraint evaluation, calculations, and value generation
    on form widgets.  Errors are surfaced through the logger and tracked in
    the statistics report; there is no Qt-signal broadcast channel.
    """

    def __init__(self, ontology_manager: OntologyManager,
                 constraint_dir: Optional[Path] = None,
                 qudt_manager=None):
        """
        Initialize dependency manager.

        Args:
            ontology_manager: OntologyManager instance
            constraint_dir: Path to constraint TTL files directory
            qudt_manager: Optional QUDTManager for unit conversions in calculations
        """
        self.ontology_manager = ontology_manager
        self.qudt_manager = qudt_manager
        self.logger = logging.getLogger(__name__)

        # Unit converter (replaces hardcoded si_unit_map dicts)
        self._prop_resolver = None
        if qudt_manager:
            from ...ontology.qudt import QUDTConverter, PropertyUnitResolver
            converter = QUDTConverter(qudt_manager)
            self._prop_resolver = PropertyUnitResolver(
                ontology_manager.graph, converter
            )

        # Initialize components
        self.constraint_manager = ConstraintManager(constraint_dir)
        self.calculation_engine = CalculationEngine()
        self.generation_engine = GenerationEngine(ontology_manager)
        
        # Active form tracking
        self.active_form = None
        self.active_class_uri = None
        self.constraints_by_trigger: Dict[str, List[Constraint]] = {}

        # Property display widgets (for population constraints with gui:targetWidget)
        self.property_display_widgets: Dict[str, QWidget] = {}  # constraint_uri -> PropertyDisplayWidget

        # Statistics tracking (always-on)
        self._constraint_evaluation_counts: Counter = Counter()  # constraint_uri -> count
        self._operation_execution_counts: Counter = Counter()    # 'visibility'/'calculation'/etc. -> count
        self._trigger_fire_counts: Counter = Counter()           # trigger_property -> count
        self._recent_errors: List = []  # Last _RECENT_ERRORS_WINDOW entries: (source_uri, message)

        # Loading mode flag - when True, generation constraints are suppressed
        self._loading_mode = False

        self.logger.info(
            f"DependencyManager initialized: "
            f"{len(self.calculation_engine.get_available_calculations())} calculations available"
        )

    # ============================================================================
    # ERROR TRACKING
    # ============================================================================

    def _record_error(self, source_uri: str, message: str) -> None:
        """Append an error to the bounded recent-errors buffer."""
        self._recent_errors.append((source_uri, message))
        if len(self._recent_errors) > _RECENT_ERRORS_WINDOW:
            self._recent_errors.pop(0)

    # ============================================================================
    # LOADING MODE CONTROL
    # ============================================================================

    def set_loading_mode(self, enabled: bool):
        """
        Enable or disable loading mode.

        When loading mode is enabled, generation constraints are suppressed to preserve
        loaded values (e.g., specimen ID). Other constraints (visibility, calculation,
        population) continue to work normally.

        Args:
            enabled: True to enable loading mode, False to disable
        """
        self._loading_mode = enabled
        self.logger.debug(f"Loading mode: {'enabled' if enabled else 'disabled'}")

    def is_loading_mode(self) -> bool:
        """
        Check if currently in loading mode.

        Returns:
            True if loading mode is active
        """
        return self._loading_mode

    # ============================================================================
    # SETUP AND CONFIGURATION
    # ============================================================================
    
    def setup_dependencies(self, form_widget: QWidget, class_uri: str):
        """
        Set up all dependencies for a form widget.
        
        Args:
            form_widget: Form widget with form_fields attribute
            class_uri: URI of the class being displayed
        """
        try:
            self.active_form = form_widget
            self.active_class_uri = class_uri
            
            # Load constraints for this class
            constraints = self.constraint_manager.get_constraints_for_class(class_uri)
            self.logger.info(f"Setting up {len(constraints)} constraints for {class_uri}")
            
            # Organize constraints by trigger
            self.constraints_by_trigger.clear()
            for constraint in constraints:
                for trigger_property in constraint.triggers:
                    if trigger_property not in self.constraints_by_trigger:
                        self.constraints_by_trigger[trigger_property] = []
                    self.constraints_by_trigger[trigger_property].append(constraint)
            
            # Create and insert PropertyDisplayWidget instances for constraints with targetWidget
            self._setup_property_display_widgets(constraints)

            # Connect Qt signals for each trigger property
            for trigger_property in self.constraints_by_trigger.keys():
                self._connect_trigger_signal(trigger_property)

            # Initialize form state (evaluate all constraints once)
            self._evaluate_all_constraints()

            self.logger.info(
                f"Dependencies setup complete for {class_uri}: "
                f"{len(self.constraints_by_trigger)} trigger properties connected, "
                f"{len(self.property_display_widgets)} property display widgets created"
            )

        except Exception as e:
            self.logger.error(f"Failed to setup dependencies: {e}", exc_info=True)
            self._record_error("setup", str(e))
    
    def _connect_trigger_signal(self, trigger_property: str) -> None:
        """Connect the appropriate change-signal on the widget bound to *trigger_property*.

        Delegates the widget-type dispatch to
        :func:`widget_values.connect_trigger_signal`.  No-op when the
        property is not in the active form.
        """
        if trigger_property not in self.active_form.form_fields:
            self.logger.debug(f"Trigger property not in form: {trigger_property}")
            return

        widget = self.active_form.form_fields[trigger_property].widget
        widget_type = widget_values.connect_trigger_signal(
            widget, lambda: self._on_trigger_changed(trigger_property)
        )
        if widget_type is not None:
            self.logger.debug(
                f"Connected signal for trigger: {trigger_property} (widget type: {widget_type})"
            )

    def _setup_property_display_widgets(self, constraints: List[Constraint]):
        """
        Create and insert PropertyDisplayWidget instances for population constraints.

        Constraints with gui:targetWidget are rendered as read-only PropertyDisplayWidget
        instances inserted below the trigger field's group in the form layout.

        Args:
            constraints: List of all constraints for the current form class
        """
        try:
            from ..widgets.base.property_display import PropertyDisplayWidget, PropertyDisplayConfig
        except ImportError:
            self.logger.warning("PropertyDisplayWidget not available, skipping display widget setup")
            return

        self.property_display_widgets.clear()

        # Find constraints with targetWidget (these are property display constraints)
        display_constraints = [c for c in constraints if hasattr(c, 'target_widget') and c.target_widget]

        if not display_constraints:
            return

        self.logger.info(f"Setting up {len(display_constraints)} property display widgets")

        # For each display constraint, create widget and insert into layout
        for constraint in display_constraints:
            try:
                # Extract title from constraint label or target_widget value
                title = constraint.label or constraint.target_widget.replace("Properties", " Properties")

                # Build PropertyDisplayConfig from constraint definition
                properties = [prop_uri for prop_uri, _ in constraint.populate_fields]
                labels = {prop_uri: label for prop_uri, label in constraint.populate_fields if label}

                # Infer follow_links for nested properties (e.g., material properties on bars)
                follow_links = self._infer_follow_links(properties)

                config = PropertyDisplayConfig(
                    title=title,
                    properties=properties,
                    property_labels=labels if labels else None,
                    follow_links=follow_links if follow_links else None
                )

                # Create PropertyDisplayWidget with ontology-driven config
                display_widget = PropertyDisplayWidget(
                    config=config,
                    ontology_manager=self.ontology_manager
                )

                # Find trigger widget to determine where to insert this display widget
                if not constraint.triggers:
                    self.logger.warning(f"Display constraint {constraint.uri} has no triggers")
                    continue

                trigger_property = constraint.triggers[0]  # Use first trigger

                # Find the trigger widget's parent group widget
                if trigger_property not in self.active_form.form_fields:
                    self.logger.warning(f"Trigger property {trigger_property} not in form fields")
                    continue

                trigger_field = self.active_form.form_fields[trigger_property]
                trigger_widget = trigger_field.widget

                # Traverse up to find the group widget (QGroupBox)
                parent = trigger_widget.parent()
                while parent and parent.parent() is not None:
                    if isinstance(parent, QGroupBox):
                        # Found the group box - add display widget to its layout
                        group_layout = parent.layout()
                        if group_layout:
                            group_layout.addWidget(display_widget)
                            self.logger.debug(
                                f"Inserted PropertyDisplayWidget '{title}' into group for {trigger_property}"
                            )
                            break
                    parent = parent.parent()
                else:
                    self.logger.warning(
                        f"Could not find group box for trigger {trigger_property}, "
                        f"adding display widget to main layout"
                    )
                    # Fallback: add to scroll area content if we can find it
                    # This is less ideal but ensures the widget is visible
                    scroll_content = self._find_scroll_content_widget()
                    if scroll_content and scroll_content.layout():
                        # Insert before the final stretch
                        layout = scroll_content.layout()
                        insert_index = layout.count() - 1  # Before stretch
                        layout.insertWidget(max(0, insert_index), display_widget)

                # Store reference to widget keyed by constraint URI
                self.property_display_widgets[constraint.uri] = display_widget

            except Exception as e:
                self.logger.error(
                    f"Failed to create PropertyDisplayWidget for constraint {constraint.uri}: {e}",
                    exc_info=True
                )

        self.logger.info(f"Created {len(self.property_display_widgets)} property display widgets")

    def _find_scroll_content_widget(self) -> Optional[QWidget]:
        """
        Find the scroll area content widget in the form.

        Returns:
            QWidget that contains the form content, or None if not found
        """
        # The form structure is: form_widget -> QVBoxLayout -> QScrollArea -> content widget
        if not self.active_form:
            return None

        layout = self.active_form.layout()
        if not layout:
            return None

        # Find QScrollArea
        for i in range(layout.count()):
            item = layout.itemAt(i)
            if item and item.widget():
                widget = item.widget()
                if isinstance(widget, QScrollArea):
                    return widget.widget()  # The content widget

        return None

    def _infer_follow_links(self, properties: List[str]) -> Optional[Dict[str, List[str]]]:
        """
        Infer which object properties need to be followed for nested property values.

        Material properties (hasWaveSpeed, hasElasticModulus, hasDensity, hasPoissonRatio)
        typically live on the Material individual, so when querying a Bar or equipment,
        we need to follow the hasMaterial link to get these values.

        Args:
            properties: List of property URIs to check

        Returns:
            Dictionary mapping link property to nested properties, or None if no links needed
        """
        # Material properties that typically need hasMaterial followed
        material_property_patterns = [
            'hasWaveSpeed', 'WaveSpeed',
            'hasElasticModulus', 'ElasticModulus',
            'hasDensity', 'Density',
            'hasPoissonRatio', 'PoissonRatio',
            'hasYieldStrength', 'YieldStrength',
        ]

        # Check which properties need material link
        needs_material = []
        for prop in properties:
            local_name = NamespaceManager.extract_local_name(prop)
            if any(pattern in local_name for pattern in material_property_patterns):
                needs_material.append(prop)

        if needs_material:
            return {'dyn:hasMaterial': needs_material}

        return None

    # ============================================================================
    # CONSTRAINT EVALUATION
    # ============================================================================

    def _on_trigger_changed(self, trigger_property: str):
        """
        Handle change in a trigger property.

        Args:
            trigger_property: URI of the property that changed
        """
        try:
            # Track trigger fire
            self._trigger_fire_counts[trigger_property] += 1

            # Get current value for debugging
            if trigger_property in self.active_form.form_fields:
                field = self.active_form.form_fields[trigger_property]
                widget = field.widget
                current_value = self._extract_widget_value(widget)

                # Check if value is URI for combo boxes
                if isinstance(widget, QComboBox):
                    data = widget.currentData()
                    text = widget.currentText()
                    self.logger.info(
                        f"Trigger changed: {trigger_property} = '{current_value}' "
                        f"(currentData={data}, currentText={text})"
                    )
                else:
                    self.logger.info(f"Trigger changed: {trigger_property} = '{current_value}'")
            else:
                self.logger.debug(f"Trigger changed: {trigger_property}")

            # Get all constraints for this trigger
            constraints = self.constraints_by_trigger.get(trigger_property, [])
            self.logger.debug(f"Found {len(constraints)} constraints for this trigger")

            # Sort by priority (higher values run first, lower values run last and can override)
            constraints = sorted(constraints, key=lambda c: c.priority, reverse=True)

            # Evaluate each constraint
            for constraint in constraints:
                self._evaluate_constraint(constraint)

        except Exception as e:
            self.logger.error(f"Error handling trigger change: {e}", exc_info=True)
            self._record_error(trigger_property, str(e))
    
    def _evaluate_all_constraints(self):
        """Evaluate all constraints for initial form state."""
        try:
            # Get all constraints sorted by priority
            all_constraints = self.constraint_manager.get_constraints_for_class(
                self.active_class_uri
            )
            
            for constraint in all_constraints:
                self._evaluate_constraint(constraint)
                
        except Exception as e:
            self.logger.error(f"Error evaluating all constraints: {e}")
    
    def _evaluate_constraint(self, constraint: Constraint):
        """
        Evaluate a single constraint and apply its operations.

        Args:
            constraint: Constraint to evaluate
        """
        try:
            # Track constraint evaluation
            self._constraint_evaluation_counts[constraint.uri] += 1

            # Get trigger values
            trigger_values = self._get_trigger_values(constraint.triggers)

            # Determine what operations this constraint has
            ops = []
            if constraint.has_visibility_ops():
                ops.append("visibility")
            if constraint.has_calculation_op():
                ops.append("calculation")
            if constraint.has_generation_op():
                ops.append("generation")
            if constraint.has_population_op():
                ops.append("population")

            self.logger.debug(
                f"Evaluating constraint '{constraint.label}' (priority {constraint.priority})"
            )
            self.logger.debug(f"  Operations: {ops}")
            self.logger.debug(f"  Trigger values: {trigger_values}")
            self.logger.debug(f"  Expected when_values: {constraint.when_values}")
            self.logger.debug(f"  Trigger logic: {constraint.trigger_logic}")

            # Evaluate condition
            condition_met = self._evaluate_condition(
                trigger_values,
                constraint.when_values,
                constraint.trigger_logic
            )

            self.logger.debug(f"  Condition met: {condition_met}")

            # Apply operations
            operations_performed = []

            # Population operations always execute (to handle both populate and clear)
            if constraint.has_population_op():
                self._action_populate(constraint, trigger_values)
                operations_performed.append("population")
                self._operation_execution_counts['population'] += 1

            if condition_met:
                # Apply other operations (visibility, calculation, generation, filtering)
                # But skip population since we already handled it above
                other_ops = self._apply_operations(constraint, trigger_values, skip_population=True)
                operations_performed.extend(other_ops)
            else:
                # Only apply inverse for constraints that manage one visibility direction
                # Constraints with both showFields AND hideFields are "complete" and don't need inversion
                # (e.g., shape constraints that explicitly define which fields to show AND hide)
                if self._should_apply_inverse(constraint):
                    inverse_ops = self._apply_inverse_operations(constraint)
                    operations_performed.extend(inverse_ops)

        except Exception as e:
            self.logger.error(f"Error evaluating constraint {constraint.uri}: {e}", exc_info=True)
            self._record_error(constraint.uri, str(e))
    
    def _get_trigger_values(self, trigger_properties: List[str]) -> Dict[str, Any]:
        """
        Get current values of trigger properties.
        
        Args:
            trigger_properties: List of property URIs
            
        Returns:
            Dictionary mapping property URI to current value
        """
        values = {}
        
        for prop_uri in trigger_properties:
            if prop_uri in self.active_form.form_fields:
                field = self.active_form.form_fields[prop_uri]
                values[prop_uri] = self._extract_widget_value(field.widget)
        
        return values
    
    def _evaluate_condition(self, trigger_values: Dict[str, Any],
                           when_values: List[str],
                           trigger_logic: Optional[TriggerLogic]) -> bool:
        """Evaluate whether constraint trigger condition is met.

        Thin wrapper threading the active ontology graph into the pure
        :func:`condition_evaluator.evaluate_condition` for class-membership
        comparisons.
        """
        return condition_evaluator.evaluate_condition(
            trigger_values, when_values, trigger_logic, self.ontology_manager.graph
        )

    def _is_instance_of_class(self, instance_uri: str, class_uri: str) -> bool:
        """Check if *instance_uri* is a member of *class_uri* in the active ontology graph."""
        return condition_evaluator.is_instance_of_class(
            self.ontology_manager.graph, instance_uri, class_uri
        )
    
    # ============================================================================
    # OPERATION APPLICATION
    # ============================================================================

    def _apply_operations(self, constraint: Constraint, trigger_values: Dict[str, Any],
                          skip_population: bool = False) -> List[str]:
        """
        Apply all operations defined in the constraint.

        Operations are executed in order:
        1. Visibility (show/hide fields)
        2. Calculations (compute derived values)
        3. Generation (generate IDs/codes)
        4. Population (populate fields from selected individual)

        Args:
            constraint: Constraint to apply
            trigger_values: Current trigger values
            skip_population: If True, skip population operations (default False)

        Returns:
            List of operation names that were performed
        """
        operations_performed = []

        # 1. Visibility operations
        if constraint.has_visibility_ops():
            if constraint.show_fields:
                self._action_show_fields(constraint.show_fields)
            if constraint.hide_fields:
                self._action_hide_fields(constraint.hide_fields)
            operations_performed.append("visibility")
            self._operation_execution_counts['visibility'] += 1

        # 2. Calculation operation
        if constraint.has_calculation_op():
            self._action_calculate(constraint)
            operations_performed.append("calculation")
            self._operation_execution_counts['calculation'] += 1

        # 3. Generation operation
        if constraint.has_generation_op():
            self._action_generate(constraint, trigger_values)
            operations_performed.append("generation")
            self._operation_execution_counts['generation'] += 1

        # 4. Population operation (can be skipped if already executed)
        if constraint.has_population_op() and not skip_population:
            self._action_populate(constraint, trigger_values)
            operations_performed.append("population")
            self._operation_execution_counts['population'] += 1

        # 5. Filtering operation
        if constraint.has_filter_op():
            self._action_filter(constraint, trigger_values)
            operations_performed.append("filtering")
            self._operation_execution_counts['filtering'] += 1

        return operations_performed

    def _should_apply_inverse(self, constraint: Constraint) -> bool:
        """
        Determine if inverse operations should be applied for this constraint.

        Inverse operations are only applied for constraints that manage visibility
        in ONE direction (either showFields OR hideFields, but not both).

        Constraints with both showFields AND hideFields are "complete" constraints
        that explicitly define the entire visibility state, so they don't need inversion.
        This prevents conflicts in mutually exclusive constraints (e.g., shape selection).

        Args:
            constraint: Constraint to check

        Returns:
            True if inverse operations should be applied
        """
        if not constraint.has_visibility_ops():
            return False

        # Check if constraint has both show and hide operations
        has_show = constraint.show_fields is not None and len(constraint.show_fields) > 0
        has_hide = constraint.hide_fields is not None and len(constraint.hide_fields) > 0

        # Only apply inverse if constraint has EITHER show OR hide, but not both
        return has_show != has_hide  # XOR: True if only one is True

    def _apply_inverse_operations(self, constraint: Constraint) -> List[str]:
        """
        Apply inverse operations when condition is not met.

        Only visibility operations have meaningful inverses.
        Calculations and generations are not inversed (they're skipped).

        Args:
            constraint: Constraint to apply inverse

        Returns:
            List of operation names that were inversed
        """
        operations_performed = []

        # Only invert visibility operations
        if constraint.has_visibility_ops():
            if constraint.show_fields:
                self._action_hide_fields(constraint.show_fields)
            if constraint.hide_fields:
                self._action_show_fields(constraint.hide_fields)
            operations_performed.append("visibility_inverse")

        return operations_performed
    
    def _action_show_fields(self, field_uris: List[str]):
        """
        Show specified fields in the form.

        Args:
            field_uris: List of property URIs to show
        """
        for field_uri in field_uris:
            self._set_field_visibility(field_uri, True)
        self.logger.debug(f"Showing {len(field_uris)} fields")

    def _action_hide_fields(self, field_uris: List[str]):
        """
        Hide specified fields in the form.

        Args:
            field_uris: List of property URIs to hide
        """
        for field_uri in field_uris:
            self._set_field_visibility(field_uri, False)
        self.logger.debug(f"Hiding {len(field_uris)} fields")

    def _action_calculate(self, constraint: Constraint):
        """Perform calculation operation with nested input resolution, unit conversion, and uncertainty propagation."""
        try:
            # Resolve all inputs (flat and nested) into SI values
            input_values = self._resolve_calculation_inputs(constraint.calculation_inputs)

            if input_values is None:
                self.logger.debug(
                    f"Skipping calculation {constraint.calculation_function}: "
                    f"could not resolve all inputs"
                )
                return

            # Extract uncertainties from QV input widgets (SI units)
            input_uncertainties = self._resolve_input_uncertainties(constraint.calculation_inputs)

            # Perform calculation with uncertainty propagation (engine works in SI)
            result, abs_uncertainty = self.calculation_engine.calculate_with_uncertainty(
                constraint.calculation_function, input_values, input_uncertainties
            )

            if result is not None:
                # Convert SI result to target property's display unit
                display_result = self._convert_result_to_target_unit(
                    result, constraint.calculation_target
                )

                # Set result in target field
                self._set_widget_value(constraint.calculation_target, display_result)

                # Propagate uncertainty to target widget (same unit conversion)
                if abs_uncertainty is not None and abs_uncertainty > 0:
                    display_uncertainty = self._convert_result_to_target_unit(
                        abs_uncertainty, constraint.calculation_target
                    )
                    self._set_widget_uncertainty(constraint.calculation_target, display_uncertainty)
                else:
                    # Clear uncertainty when inputs have none
                    self._set_widget_uncertainty(constraint.calculation_target, 0.0)

                self.logger.info(
                    f"Calculation result: {constraint.calculation_function} = {result} (SI) "
                    f"-> {display_result} (display) -> {constraint.calculation_target}"
                    f"{f', uncertainty={abs_uncertainty:.6g}' if abs_uncertainty else ''}"
                )
        except Exception as e:
            self.logger.error(f"Calculation failed: {e}", exc_info=True)
            self._record_error(constraint.uri, str(e))

    def _resolve_calculation_inputs(self, inputs: List) -> Optional[Dict[str, float]]:
        """
        Resolve all calculation inputs to SI values.

        Handles two input types:
        - Flat str (URI): Extract value from form widget, convert to SI
        - Nested tuple: Follow property path from form field through individuals

        Returns:
            Dict mapping param names to SI float values, or None if any input missing
        """
        resolved = {}

        for inp in inputs:
            if isinstance(inp, tuple):
                # Nested tuple: (form_field, ...path..., param_name)
                result = self._resolve_nested_input(inp)
                if result is None:
                    return None
                param_name, value = result
                resolved[param_name] = value
            else:
                # Flat URI: direct form field
                result = self._resolve_flat_input(inp)
                if result is None:
                    return None
                param_name, value = result
                resolved[param_name] = value

        return resolved

    def _resolve_flat_input(self, property_uri: str) -> Optional[tuple]:
        """
        Resolve a flat form field input to (param_name, si_value).

        Extracts widget value, looks up the property's dyn:hasUnit,
        and converts the value to SI.
        """
        if property_uri not in self.active_form.form_fields:
            self.logger.debug(f"Flat input {property_uri} not in form fields")
            return None

        field = self.active_form.form_fields[property_uri]
        raw_value = self._extract_widget_value(field.widget)

        if raw_value is None or raw_value == "" or raw_value == 0:
            self.logger.debug(f"Flat input {property_uri} has no value")
            return None

        # Handle QuantityValueWidget dict values
        if isinstance(raw_value, dict):
            raw_value = raw_value.get('value', raw_value)

        try:
            numeric_value = float(raw_value)
        except (ValueError, TypeError):
            self.logger.debug(f"Flat input {property_uri} not numeric: {raw_value}")
            return None

        # Convert to SI using property's unit
        si_value = self._convert_to_si(numeric_value, property_uri)

        # Use URI local name as param name
        param_name = NamespaceManager.extract_local_name(property_uri)
        self.logger.debug(f"Flat input resolved: {param_name} = {si_value} (SI)")
        return (param_name, si_value)

    def _resolve_nested_input(self, path_tuple: tuple) -> Optional[tuple]:
        """
        Resolve a nested property path input to (param_name, si_value).

        Path tuple: (form_field_uri, ...intermediate_props..., param_name_str)
        - First element: form field URI to get the selected individual
        - Middle elements: property URIs forming the resolution path
        - Last element: string literal param name for the calc function

        Example: ("dyn:hasStrikerBar", "dyn:hasLength", "striker_length")
          1. Get selected individual from hasStrikerBar combo
          2. Query individual for hasLength value
          3. Return ("striker_length", si_value)
        """
        if len(path_tuple) < 3:
            self.logger.warning(f"Nested input too short: {path_tuple}")
            return None

        form_field_uri = path_tuple[0]
        property_path = list(path_tuple[1:-1])  # intermediate property URIs
        param_name = path_tuple[-1]  # string param name

        # Get the selected individual URI from the form field
        if form_field_uri not in self.active_form.form_fields:
            self.logger.debug(f"Nested input form field {form_field_uri} not found")
            return None

        field = self.active_form.form_fields[form_field_uri]
        individual_uri = self._extract_widget_value(field.widget)

        if not individual_uri or not str(individual_uri).strip():
            self.logger.debug(f"No individual selected for {form_field_uri}")
            return None

        individual_uri = str(individual_uri)

        # Follow property path through individuals
        current_uri = individual_uri
        for i, prop_uri in enumerate(property_path):
            # Query the current individual for this property
            prop_values = self.ontology_manager.get_individual_property_values(
                current_uri, [prop_uri]
            )
            value = prop_values.get(prop_uri)

            if value is None:
                # Try with local name variant
                local_name = NamespaceManager.extract_local_name(prop_uri)
                for key, val in prop_values.items():
                    if local_name in key:
                        value = val
                        break

            if value is None:
                self.logger.debug(
                    f"Nested path broken at step {i}: {prop_uri} on {current_uri}"
                )
                return None

            if i < len(property_path) - 1:
                # Intermediate hop: value is a URI to follow
                current_uri = str(value)
            else:
                # Final hop: value is the numeric result
                # Handle measurement dicts from QuantityValue properties
                if isinstance(value, dict) and 'value' in value:
                    value = value['value']
                try:
                    numeric_value = float(value)
                except (ValueError, TypeError):
                    self.logger.debug(f"Nested path final value not numeric: {value}")
                    return None

                # Convert to SI using the final property's unit
                last_prop_uri = prop_uri
                si_value = self._convert_to_si(numeric_value, last_prop_uri)

                self.logger.debug(
                    f"Nested input resolved: {param_name} = {si_value} (SI) "
                    f"via {form_field_uri} -> {' -> '.join(property_path)}"
                )
                return (param_name, si_value)

        return None

    def _get_property_unit(self, property_uri: str) -> Optional[str]:
        """Get the dyn:hasUnit annotation for a property.

        Delegates to :class:`PropertyUnitResolver` when available, otherwise
        returns ``None`` — without QUDT plumbing the unit cannot be resolved.

        Returns:
            Unit URI string (e.g., "unit:MicroSEC") or None.
        """
        if self._prop_resolver is None:
            return None
        return self._prop_resolver.get_property_unit(property_uri)

    def _convert_to_si(self, value: float, property_uri: str) -> float:
        """Convert a value from its property's storage unit to SI base unit.

        Uses PropertyUnitResolver to read the unit from the ontology and
        auto-resolve the SI base unit from QUDT data. No hardcoded maps.
        Falls back to returning the value unchanged if no resolver available.
        """
        if self._prop_resolver:
            return self._prop_resolver.property_value_to_si(value, property_uri)
        return value

    def _convert_result_to_target_unit(self, si_value: float, target_property_uri: str) -> float:
        """Convert an SI result to the target property's display unit.

        Uses PropertyUnitResolver to read the unit from the ontology.
        Falls back to returning the SI value unchanged if no resolver available.
        """
        if self._prop_resolver:
            return self._prop_resolver.property_value_from_si(si_value, target_property_uri)
        return si_value
    
    def _resolve_input_uncertainties(self, inputs: List) -> Dict[str, float]:
        """Extract absolute uncertainties from QuantityValue input widgets, converted to SI.

        Only flat URI inputs are checked (nested tuple inputs reference individual
        properties which don't carry widget-level uncertainty).

        Args:
            inputs: List of flat property URI strings or nested tuples.

        Returns:
            Dict mapping param names (URI local name) to SI absolute uncertainties.
        """
        if widget_values.QuantityValueWidget is None:
            return {}
        QuantityValueWidget = widget_values.QuantityValueWidget

        uncertainties = {}
        for inp in inputs:
            if isinstance(inp, tuple):
                continue  # Nested inputs: no widget uncertainty

            if inp not in self.active_form.form_fields:
                continue

            field = self.active_form.form_fields[inp]
            widget = field.widget

            if isinstance(widget, QuantityValueWidget):
                unc = widget.uncertainty_spinbox.value()
                if unc > 0:
                    si_unc = self._convert_to_si(unc, inp)
                    param_name = NamespaceManager.extract_local_name(inp)
                    uncertainties[param_name] = si_unc

        return uncertainties

    def _set_widget_uncertainty(self, property_uri: str, uncertainty: float) -> None:
        """Set absolute uncertainty on the QuantityValueWidget bound to *property_uri*.

        No-op when the target is not a QuantityValueWidget.
        """
        field = self.active_form.form_fields.get(property_uri)
        if field is not None:
            widget_values.set_widget_uncertainty(field.widget, uncertainty)

    def _action_generate(self, constraint: Constraint, trigger_values: Dict[str, Any]):
        """Generate value from template operation."""
        try:
            # Skip generation during loading mode to preserve loaded values
            if self._loading_mode:
                self.logger.debug(
                    f"Skipping generation for {constraint.generation_target} (loading mode active)"
                )
                return

            # Prepare inputs for generation (pass property URIs directly)
            inputs = {}
            for input_prop in constraint.generation_inputs:
                if input_prop in trigger_values:
                    inputs[input_prop] = trigger_values[input_prop]
                    self.logger.debug(f"Generation input: {input_prop} = {trigger_values[input_prop]}")

            # Extract material code using the generation engine
            # The engine will search for any key containing 'Material'
            material_code = self.generation_engine._extract_material_code(**inputs)
            self.logger.debug(f"Extracted material code: '{material_code}'")

            # Prepare template inputs with simple names
            template_inputs = {"materialCode": material_code}

            # Check if template requires sequence number and add it automatically
            if "{sequence}" in constraint.generation_template:
                if material_code and material_code != "UNKNOWN":
                    # Get next sequence number for this material
                    sequence = self.generation_engine._get_next_specimen_sequence(material_code)
                    self.logger.debug(f"Generated sequence number {sequence} for material code '{material_code}'")
                else:
                    # Default to sequence 1 if material code unavailable
                    sequence = 1
                    self.logger.warning(f"Material code extraction failed (got '{material_code}'), using sequence 1")

                # Add sequence to template inputs
                template_inputs["sequence"] = sequence

            # Generate value
            result = self.generation_engine.generate(
                constraint.generation_template,
                template_inputs
            )

            # Set result in target field
            self._set_widget_value(constraint.generation_target, result)
            self.logger.info(
                f"Generation result: '{result}' -> {constraint.generation_target}"
            )
        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            self._record_error(constraint.uri, str(e))

    def _action_filter(self, constraint: Constraint, trigger_values: Dict[str, Any]):
        """
          Apply filtering operations to ObjectProperty dropdown widgets.

          This filters the available choices in dropdown widgets based on class membership.
          Only affects fields specified in apply_to_fields.

          Args:
              constraint: Constraint with filter operations
              trigger_values: Current trigger values (not currently used but kept for consistency)
          """

        try:
            # Determine which fields the filtering applies to
            target_fields = constraint.apply_to_fields if constraint.apply_to_fields is not None else []

            if not target_fields:
                self.logger.warning(f"Filter constraint {constraint.label} has no target fields")

            self.logger.info(f"Applying filters to {len(target_fields)} fields")

            # Apply filters to each target field
            for field_uri in target_fields:
                widget_info = self.active_form.form_fields.get(field_uri)

                if not widget_info:
                    self.logger.warning(f"Field {field_uri} not found in form")
                    continue

                widget = widget_info.widget

                # Only apply to QComboBox widgets (ObjectProperty dropdowns)
                if not isinstance(widget, QComboBox):
                    self.logger.debug(f"Skipping {field_uri} - not a combo box")
                    continue

                # Get the property metadata to find the range class
                prop_metadata =  widget_info.property_metadata
                if not prop_metadata or not hasattr(prop_metadata, 'range_class'):
                    self.logger.warning(f"Cannot filter {field_uri} - no range class info")
                    continue

                # Apply the filter by repopulating the combo box
                self._repopulate_combo_with_filter(
                    widget=widget,
                    range_class=prop_metadata.range_class,
                    exclude_classes=constraint.exclude_classes,
                    filter_by_classes=constraint.filter_by_classes,
                    is_required=prop_metadata.is_required
                )

                self.logger.info(f"Applied filter to {field_uri}")

        except Exception as e:
            self.logger.error(f"Filter operation failed: {e}", exc_info=True)
            self._record_error(constraint.uri, str(e))

    def _action_populate(self, constraint: Constraint, trigger_values: Dict[str, Any]):
        """
        Apply population operations - populate fields from a selected individual's properties.

        This operation queries the ontology for the selected individual's properties
        and populates corresponding form fields or PropertyDisplayWidget instances.

        Args:
            constraint: Constraint with population operations
            trigger_values: Current trigger values (should contain the selected individual URI)
        """
        try:
            if not constraint.populate_fields:
                return

            # Get the trigger value (selected individual URI)
            # Assume single trigger for population constraints
            if not constraint.triggers:
                self.logger.warning("Population constraint has no triggers")
                return

            trigger_property = constraint.triggers[0]
            selected_individual_uri = trigger_values.get(trigger_property)

            # Check if no valid individual selected (None, empty, or placeholder text)
            is_placeholder = (
                not selected_individual_uri or
                selected_individual_uri == "" or
                str(selected_individual_uri).startswith("(")
            )

            # Check if this is a PropertyDisplayWidget constraint
            is_display_widget = constraint.target_widget is not None

            if is_placeholder:
                self.logger.debug("No individual selected for population")

                if is_display_widget:
                    # Clear PropertyDisplayWidget
                    display_widget = self.property_display_widgets.get(constraint.uri)
                    if display_widget:
                        display_widget.clear()
                else:
                    # Reset populated fields to defaults and re-enable them when selection is cleared
                    for property_uri, _ in constraint.populate_fields:
                        if property_uri in self.active_form.form_fields:
                            self._reset_widget_to_default(property_uri)
                            # Always re-enable fields when clearing selection
                            # (make_read_only only applies when a batch IS selected)
                            self._set_widget_enabled(property_uri, True)
                return

            self.logger.info(
                f"Populating {len(constraint.populate_fields)} fields from {selected_individual_uri}"
            )

            # Query property values from ontology - need to handle nested properties
            # For bar material properties, query both bar properties and follow material link
            property_values = self._query_nested_properties(
                selected_individual_uri,
                constraint.populate_fields
            )

            if is_display_widget:
                # Populate PropertyDisplayWidget using the new ontology-driven API
                display_widget = self.property_display_widgets.get(constraint.uri)
                if display_widget:
                    # Use setIndividual for ontology-driven property display
                    # The widget's config (set during setup) handles property resolution
                    display_widget.setIndividual(selected_individual_uri)
                    self.logger.debug(f"Updated PropertyDisplayWidget with {len(display_widget.property_widgets)} properties")
            else:
                # Populate regular form fields
                populated_trigger_properties = []
                for property_uri, display_label in constraint.populate_fields:
                    value = property_values.get(property_uri)

                    if value:
                        self.logger.debug(f"  Setting {property_uri} = {value}")
                        self._set_widget_value(property_uri, value)

                        # Make read-only if requested
                        if constraint.make_read_only:
                            self._set_widget_enabled(property_uri, False)

                        # Track if this is a trigger property for any constraint
                        if self._is_trigger_property(property_uri):
                            populated_trigger_properties.append(property_uri)
                    else:
                        # No value found - reset to default, keep read-only state
                        self.logger.debug(f"  No value found for {property_uri}, resetting to default")
                        self._reset_widget_to_default(property_uri)
                        # Keep disabled if make_read_only is True
                        if not constraint.make_read_only:
                            self._set_widget_enabled(property_uri, True)

                # Re-evaluate constraints for any populated trigger properties
                # This ensures visibility/other constraints respond to programmatically set values
                for trigger_prop in populated_trigger_properties:
                    self.logger.debug(f"Re-evaluating constraints for populated trigger: {trigger_prop}")
                    self._on_trigger_changed(trigger_prop)

        except Exception as e:
            self.logger.error(f"Population operation failed: {e}", exc_info=True)
            self._record_error(constraint.uri, str(e))

    def _query_nested_properties(self, individual_uri: str, populate_fields: List[tuple]) -> Dict[str, Any]:
        """
        Query properties, following object property links when needed.

        For bar individuals, this queries the bar's direct properties and follows
        the hasMaterial link to get material properties.

        Args:
            individual_uri: URI of the individual to query
            populate_fields: List of (property_uri, display_label) tuples

        Returns:
            Dictionary mapping property URIs to values
        """
        property_uris = [prop_uri for prop_uri, _ in populate_fields]

        # First, query direct properties
        property_values = self.ontology_manager.get_individual_property_values(
            individual_uri,
            property_uris
        )

        # Check if any requested properties are missing (they might be on a related individual)
        missing_properties = [uri for uri in property_uris if uri not in property_values]

        if missing_properties:
            # Check if this individual has a hasMaterial property
            material_uri_result = self.ontology_manager.get_individual_property_values(
                individual_uri,
                ['dyn:hasMaterial']
            )

            material_uri = material_uri_result.get('dyn:hasMaterial')
            if material_uri:
                # Query material properties
                material_properties = self.ontology_manager.get_individual_property_values(
                    material_uri,
                    missing_properties
                )
                # Merge material properties into result
                property_values.update(material_properties)

                # Also add the material name/URI itself if requested
                if 'dyn:hasMaterial' in property_uris:
                    property_values['dyn:hasMaterial'] = material_uri

        return property_values

    def _is_trigger_property(self, property_uri: str) -> bool:
        """
        Check if a property is a trigger for any constraint.

        Args:
            property_uri: URI of the property to check

        Returns:
            True if property is a trigger for any constraint
        """
        return property_uri in self.constraints_by_trigger

    # ============================================================================
    # WIDGET VALUE HELPERS
    # ============================================================================
    
    # Thin orchestrator wrappers — widget-type dispatch lives in widget_values.py.

    def _extract_widget_value(self, widget: QWidget) -> Any:
        """Read current value from *widget* (delegates to widget_values)."""
        return widget_values.extract_widget_value(widget)

    def _set_widget_value(self, property_uri: str, value: Any) -> None:
        """Set *value* on the widget bound to *property_uri*."""
        field = self.active_form.form_fields.get(property_uri)
        if field is not None:
            widget_values.set_widget_value(field.widget, value, logger=self.logger)

    def _set_field_visibility(self, field_uri: str, visible: bool) -> None:
        """Toggle widget + label visibility for *field_uri*."""
        field = self.active_form.form_fields.get(field_uri)
        if field is not None:
            widget_values.set_field_visibility(field, visible)

    def _set_widget_enabled(self, property_uri: str, enabled: bool) -> None:
        """Enable or disable the widget bound to *property_uri*."""
        field = self.active_form.form_fields.get(property_uri)
        if field is not None:
            widget_values.set_widget_enabled(field.widget, enabled)

    def _reset_widget_to_default(self, property_uri: str) -> None:
        """Reset the widget bound to *property_uri* to a sensible default."""
        field = self.active_form.form_fields.get(property_uri)
        if field is not None:
            widget_values.reset_widget_to_default(field.widget)

    def _repopulate_combo_with_filter(self, widget: QComboBox, range_class: str,
                                          exclude_classes: Optional[List[str]] = None,
                                          filter_by_classes: Optional[List[str]] = None,
                                          is_required: bool = False):
        """
        Repopulate a combo box with filtered choices.

        Args:
            widget: QComboBox to repopulate
            range_class: The range class for the property
            exclude_classes: List of class URIs to exclude individuals from
            filter_by_classes: List of class URIs to only include individuals from
            is_required: Whether the field is required (affects empty option)
        """
        # Store current selection
        current_value = widget.currentData()

        # Clear and repopulate
        widget.clear()

        # Add empty option for non-required fields
        if not is_required:
            widget.addItem("(Select...)", "")

        try:
            # Get all individuals of the range class
            result = self.ontology_manager.domain_queries.get_instances_of_class(
                range_class,
                include_subclasses=True
            )

            # Filter the results
            filtered_result = []
            for instance in result:
                instance_uri = instance['uri']

                # Apply exclude filter
                if exclude_classes:
                    should_exclude = False
                    for exclude_class in exclude_classes:
                        if self._is_instance_of_class(instance_uri, exclude_class):
                            should_exclude = True
                            self.logger.debug(f"Excluding {instance_uri} (instance of {exclude_class})")
                            break
                    if should_exclude:
                        continue

                # Apply positive filter
                if filter_by_classes:
                    should_include = False
                    for filter_class in filter_by_classes:
                        if self._is_instance_of_class(instance_uri, filter_class):
                            should_include = True
                            break
                    if not should_include:
                        self.logger.debug(f"Filtering out {instance_uri} (not instance of filter classes)")
                        continue

                # Passed all filters
                filtered_result.append(instance)

            # Add filtered items to combo box
            for instance in filtered_result:
                uri = instance['uri']
                display_name = instance['name']
                widget.addItem(display_name, uri)

            # Restore selection if it's still in the list
            if current_value:
                index = widget.findData(current_value)
                if index >= 0:
                    widget.setCurrentIndex(index)

            self.logger.info(f"Filtered combo box: {len(result)} -> {len(filtered_result)} items")

        except Exception as e:
            self.logger.error(f"Failed to repopulate combo with filter: {e}", exc_info=True)
            widget.addItem("(Error loading data)", "")
    
    # ============================================================================
    # PUBLIC API
    # ============================================================================
    
    def reload_constraints(self):
        """Reload constraints from TTL files."""
        self.constraint_manager.reload()
        if self.active_form and self.active_class_uri:
            self.setup_dependencies(self.active_form, self.active_class_uri)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive dependency manager statistics for testing and debugging.

        Returns:
            Dictionary following unified statistics structure:
            - configuration: Static setup (capabilities, manager status)
            - execution: Runtime operations (evaluations, executions, triggers)
            - health: Component health (active state, signal emissions)
            - errors: Error tracking
            - components: Nested ConstraintManager statistics
        """
        return {
            'configuration': {
                'constraint_manager_loaded': self.constraint_manager is not None,
                'available_calculations': len(self.calculation_engine.get_available_calculations()),
            },
            'execution': {
                'total_evaluations': sum(self._constraint_evaluation_counts.values()),
                'constraint_evaluations': {
                    'by_constraint': dict(self._constraint_evaluation_counts)
                },
                'operation_executions': {
                    'by_type': dict(self._operation_execution_counts)
                },
                'trigger_fires': {
                    'by_property': dict(self._trigger_fire_counts)
                },
                'most_active_trigger': max(self._trigger_fire_counts.items(), key=lambda x: x[1])[0] if self._trigger_fire_counts else None
            },
            'health': {
                'active_state': {
                    'has_active_form': self.active_form is not None,
                    'active_class': self.active_class_uri,
                    'active_triggers': len(self.constraints_by_trigger),
                    'connected_signals': sum(len(constraints) for constraints in self.constraints_by_trigger.values())
                }
            },
            'errors': {
                'total_errors': len(self._recent_errors),
                'recent_errors': self._recent_errors[-5:]
            },
            'components': {
                'constraint_manager': self.constraint_manager.get_statistics()
            }
        }

