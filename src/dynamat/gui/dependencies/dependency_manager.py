"""
Orchestrate form-widget dependencies declared as TTL constraints.

Role
----
Connects form widgets to constraints loaded from TTL by
:class:`ConstraintManager`, wires Qt change-signals on trigger widgets
through :mod:`widget_values`, evaluates conditions through
:mod:`condition_evaluator`, and dispatches the matched operations
(visibility, calculation, generation, population, filtering) to
sub-engines.  Acts as the single entry point that
:class:`OntologyFormBuilder` instantiates after building a form.

Errors are surfaced through three channels — there is no Qt-signal

broadcast:

1. ``self.logger.error(..., exc_info=True)`` with full traceback.
2. The bounded ``_recent_errors`` buffer (last
   ``_RECENT_ERRORS_WINDOW`` entries, exposed via
   ``get_statistics()['errors']``).
3. ``_constraint_evaluation_counts`` /
   ``_operation_execution_counts`` Counters for telemetry.

Ontology Terms
--------------
- ``dyn:Specimen``, ``dyn:MechanicalTest`` — typical form classes whose
  constraints land here.
- ``dyn:hasMaterial`` — followed by :meth:`_query_nested_properties` to
  reach material-side properties on bar individuals.
- ``dyn:hasUnit`` — read via :meth:`DomainQueries.get_property_unit`
  / :meth:`convert_property_to_si` / :meth:`convert_property_from_si`
  for SI conversion in calculation operations.
- ``qudt:hasQuantityKind`` — read via
  :meth:`DomainQueries.get_property_quantity_kind` on a calculation's
  target and flat inputs to gate compositional display units
  (:meth:`_derive_compositional_target_unit`).
- ``qudt:QuantityValue`` — the measurement pattern ``QuantityValueWidget``
  edits; uncertainty propagation reads/writes it.
- ``dc:source`` — a calculation target is marked ``"Computed"``
  (:data:`~dynamat.ontology.types.COMPUTED_SOURCE`), so the saved
  QuantityValue node records that code produced it.  No
  ``prov:wasGeneratedBy``: a form record is not an activity and no
  activity node exists at save time.
- ``gui:targetWidget`` — when present, the population action renders into
  a :class:`PropertyDisplayWidget` instead of regular form fields.

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.widget_values` — widget-type dispatch
  (extract / set / reset / connect-signal) for primitive + QV widgets.
- :mod:`dynamat.ontology.rules.condition_evaluator` — pure-function
  trigger-pattern matcher.
- :mod:`dynamat.ontology.rules.constraint_manager` — TTL constraint
  loader returning :class:`Constraint` instances.
- :mod:`dynamat.ontology.rules.calculation_engine`,
  :mod:`dynamat.ontology.rules.generation_engine` — operation
  executors invoked from :meth:`_action_calculate` /
  :meth:`_action_generate`.
- :mod:`dynamat.ontology.rules.rule_evaluator` — the Qt-free twin
  behind the save gate; shares the trigger read
  (``rule_trigger_values``), the calculation grouping
  (``calculation_rules_by_target``) and the cascade bound
  (``MAX_RETRIGGER_DEPTH``), and must reach the same outcome (the
  scenario baseline in ``tests/gui/dependencies/scenarios`` runs every
  scenario on both).
- :mod:`dynamat.ontology.query.domain_queries` — backs the unit-
  resolution façade (``ontology_manager.domain_queries.*``) used by
  :meth:`_convert_to_si` and :meth:`_convert_result_to_target_unit`
  for unit-aware calculation I/O.

Notes
-----
Rule semantics decided 2026-10-09, identical in :class:`RuleEvaluator`:

- **Order.**  Rules run in descending ``gui:priority`` (the initial pass,
  :meth:`run_full_pass` after a load, and each trigger change); a
  record's key order never decides an outcome.
- **Calculated fields** are settled once the outermost change is done
  (:meth:`_settle_calculations`): the last applicable rule whose inputs
  resolve writes the target, otherwise it is cleared; a hidden target
  is cleared and recomputed when shown again.
- **Hidden fields** do not drive other rules: a hidden trigger reads as
  unset, a hidden input does not resolve, and a visibility change
  re-runs the rules the field triggers.  The widget keeps its value.
- **The placeholder** ``"(Select...)"`` is not a value
  (:func:`condition_evaluator.is_placeholder`).
- **Generated fields** follow their inputs too
  (:meth:`_settle_generations`): cleared on a user change when no
  generation rule applies, never while a record loads and never on a
  locked (read-only) ID.
"""

from __future__ import annotations

import logging
import weakref
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PyQt6 import sip
from PyQt6.QtWidgets import QComboBox, QGroupBox, QScrollArea, QWidget
from rdflib import URIRef
from rdflib.namespace import RDFS

from ...ontology import NamespaceManager, OntologyManager
from ...ontology.core.precision import decimals_for, round_calculated
from ...ontology.types import COMPUTED_SOURCE
from ...ontology.rules import condition_evaluator
from ...ontology.rules._kwarg_helpers import _extract_kwarg
from ...ontology.rules.calculation_engine import CalculationEngine
from ...ontology.rules.constraint_manager import Constraint, ConstraintManager, TriggerLogic
from ...ontology.rules.generation_engine import GenerationEngine
from ...ontology.rules.rule_evaluator import (
    MAX_RETRIGGER_DEPTH,
    calculation_rules_by_target,
    generation_rules_by_target,
    rule_trigger_values,
)
from ..core.data_handler import is_rule_hidden
from . import widget_values

if TYPE_CHECKING:
    from ..widgets.base.property_display import PropertyDisplayWidget

logger = logging.getLogger(__name__)

# Bounded buffer for the last-N constraint-evaluation errors (read via
# ``get_statistics()['errors']``).  Pattern mirrors widget_factory's
# ``_RECENT_ERRORS_WINDOW`` (commit 673e94a).
_RECENT_ERRORS_WINDOW = 10

# ----------------------------------------------------------------------
# Compositional display units for calculated results
# ----------------------------------------------------------------------
# A calculation result is normally written back in the target
# property's static ``dyn:hasUnit`` (e.g. ``unit:MilliM2`` for
# cross-section).  When the rule is a pure power composition of its
# inputs' quantity kind, the display unit follows the inputs instead,
# so a diameter typed in ``unit:IN`` yields a cross-section in
# ``unit:IN2`` rather than an awkward ``MilliM2`` conversion.
#
# Contract (``DependencyManager._derive_compositional_target_unit``):
# - Gate is the quantity KIND, not the calculation name: the target
#   property's ``qudt:hasQuantityKind`` must be the power-composed kind
#   of the shared kind of every flat input (``_POWER_COMPOSITIONS``).
#   Nested-tuple inputs carry no widget and are ignored.
# - All flat inputs in the same unit -> that unit raised to the power
#   (QUDT ``conversion_multiplier`` lookup, no URI table).
# - Flat inputs in different units -> the target kind's SI unit
#   (the engine already computed in SI, so the value is shown as-is).
#   The target widget's decimal count is widened to follow the result's
#   magnitude (``ontology.core.precision.decimals_for``) so an SI
#   display (e.g. square metres for a specimen-sized cross-section)
#   keeps at least 6 significant figures instead of the widget's
#   default fixed 6 decimals.  The uncertainty spinbox follows the same
#   rule on its own (``widgets.base.uncertainty_spinbox``).
# - Anything else (kind mismatch, no flat input, an input widget with
#   no unit, no QUDT match) -> ``None``: the static ``dyn:hasUnit``.
#
# Volume (Length -> Volume, power 3) is safe because the curated QUDT
# unit dictionary (ontology/qudt/qudt_units.ttl) gives every unit an
# explicit factor and pins that units of one kind share a factor only
# in documented alias groups; the old downloaded vocabulary had six
# Volume units defaulted to 1.0 and resolved metres to BBL.
#
# Deferred, with trigger:
# - Full dimensional analysis (Mass + Length + Time -> Force, ...):
#   needed once a rule composes different kinds rather than one kind
#   raised to a power.  QUDT dimension vectors are not in the cache
#   today, so that step has no data to run on yet.
_LENGTH_QUANTITY_KIND_URI = "http://qudt.org/vocab/quantitykind/Length"
_AREA_QUANTITY_KIND_URI = "http://qudt.org/vocab/quantitykind/Area"
_VOLUME_QUANTITY_KIND_URI = "http://qudt.org/vocab/quantitykind/Volume"

# (input kind, target kind) -> exponent.  Physics fact.
_POWER_COMPOSITIONS: dict[tuple[str, str], int] = {
    (_LENGTH_QUANTITY_KIND_URI, _AREA_QUANTITY_KIND_URI): 2,
    (_LENGTH_QUANTITY_KIND_URI, _VOLUME_QUANTITY_KIND_URI): 3,
}

# Every DependencyManager constructed in the session, held weakly, so a
# catalog change made on one page can re-apply the filter rules of the
# forms open on every other (reapply_filters_on_open_forms).  Pages own
# their managers in several shapes (a form builder's, a page's own), so
# a registry beats walking each page for them.
_LIVE_MANAGERS: weakref.WeakSet[DependencyManager] = weakref.WeakSet()


def reapply_filters_on_open_forms() -> None:
    """
    Re-apply the dropdown filter rules on every open form.

    The second half of a mid-session catalog refresh:
    :func:`~dynamat.gui.core.widget_factory.refresh_catalog_fields`
    refills each catalog dropdown with its full range, and this narrows
    the filtered ones again (:meth:`DependencyManager.reapply_filters`).
    """
    for manager in list(_LIVE_MANAGERS):
        manager.reapply_filters()


class DependencyManager:
    """
    Manage form-widget dependencies declared as TTL constraints.

    Coordinates constraint evaluation, calculations, generations,
    population, and filtering on a form whose fields are described in
    the ontology.  Errors are surfaced through the logger, the bounded
    ``_recent_errors`` buffer, and the per-constraint / per-operation
    Counters returned by :meth:`get_statistics` — there is no Qt-signal
    broadcast channel.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology used for class-membership checks, property
        lookups, individual queries, and unit resolution (via
        ``ontology_manager.domain_queries``).
    constraint_dir : pathlib.Path or None, optional
        Directory containing constraint TTL files.  When ``None``,
        :class:`ConstraintManager` falls back to ``Config.ONTOLOGY_DIR /
        "constraints"``.

    Attributes
    ----------
    ontology_manager : OntologyManager
        The injected ontology manager.
    constraint_manager : ConstraintManager
        Loads and caches constraint TTL.
    calculation_engine : CalculationEngine
        Resolves and runs calculation functions with uncertainty
        propagation.
    generation_engine : GenerationEngine
        Renders ``{placeholder}`` templates against trigger values.
    active_form : QWidget or None
        The form currently wired up; ``None`` until
        :meth:`setup_dependencies` runs.
    active_class_uri : str or None
        URI of the class whose constraints are active.
    constraints_by_trigger : dict[str, list[Constraint]]
        Reverse index from trigger property URI to constraints
        depending on it.
    property_display_widgets : dict[str, PropertyDisplayWidget]
        Constraint URI → :class:`PropertyDisplayWidget` for population
        constraints that render to a target widget.
    """

    def __init__(self, ontology_manager: OntologyManager,
                 constraint_dir: Path | None = None):
        self.ontology_manager = ontology_manager
        self.logger = logging.getLogger(__name__)
        _LIVE_MANAGERS.add(self)

        # Unit conversion is delegated to ontology_manager.domain_queries
        # (lazy PropertyUnitResolver lives there now — single instantiation
        # site reused by every consumer that needs SI conversion).

        # Initialize components
        self.constraint_manager = ConstraintManager(constraint_dir)
        self.calculation_engine = CalculationEngine()
        self.generation_engine = GenerationEngine(ontology_manager)

        # Active form tracking
        self.active_form: QWidget | None = None
        self.active_class_uri: str | None = None
        self.constraints_by_trigger: dict[str, list[Constraint]] = {}

        # Property display widgets (for population constraints with gui:targetWidget)
        self.property_display_widgets: dict[str, "PropertyDisplayWidget"] = {}

        # Statistics tracking (always-on)
        self._constraint_evaluation_counts: Counter = Counter()  # constraint_uri -> count
        self._operation_execution_counts: Counter = Counter()    # 'visibility'/'calculation'/etc. -> count
        self._trigger_fire_counts: Counter = Counter()           # trigger_property -> count
        self._recent_errors: list[tuple[str, str]] = []          # last _RECENT_ERRORS_WINDOW (source_uri, message)

        # Loading mode flag - when True, generation constraints are suppressed
        self._loading_mode = False

        # Rule-pass bookkeeping (see _settle_calculations).
        self._calc_rules_by_target: dict[str, list[Constraint]] = {}
        self._touched_calc_targets: set[str] = set()
        self._gen_rules_by_target: dict[str, list[Constraint]] = {}
        self._touched_gen_targets: set[str] = set()
        self._evaluation_depth = 0       # nesting of rule evaluation (signals re-enter)
        self._visibility_cascade_depth = 0
        self._in_full_pass = False
        self._settling = False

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

    def set_loading_mode(self, enabled: bool) -> None:
        """
        Enable or disable loading mode.

        While loading mode is active, generation constraints are
        suppressed so loaded values (e.g. specimen ID) are preserved.
        Visibility and population operations still run; calculated
        fields are not settled while values arrive (an input may load
        after its target) but by the full pass the load ends with
        (:meth:`run_full_pass`, which settles them in loading mode too).

        Parameters
        ----------
        enabled : bool
            ``True`` to suppress generation, ``False`` to resume normal
            dispatch.
        """
        self._loading_mode = enabled
        self.logger.debug(f"Loading mode: {'enabled' if enabled else 'disabled'}")

    def is_loading_mode(self) -> bool:
        """
        Return whether loading mode is currently active.

        Returns
        -------
        bool
            ``True`` when loading mode is active.
        """
        return self._loading_mode

    # ============================================================================
    # SETUP AND CONFIGURATION
    # ============================================================================

    def setup_dependencies(self, form_widget: QWidget, class_uri: str) -> None:
        """
        Wire constraints, signals, and display widgets to a form.

        Loads constraints for *class_uri*, builds the
        :attr:`constraints_by_trigger` index, inserts
        :class:`PropertyDisplayWidget` instances for ``gui:targetWidget``
        constraints, connects change-signals on every trigger widget,
        and runs an initial pass over all constraints to settle
        visibility / population state.

        Parameters
        ----------
        form_widget : QWidget
            Form whose ``form_fields`` mapping (URI → :class:`FormField`)
            is the dispatch target.
        class_uri : str
            URI of the class whose constraints should be loaded. Accepts
            prefixed shorthand (``"dyn:Specimen"``), full URI
            (``"https://dynamat.utep.edu/ontology#Specimen"``), or bare
            local name (``"Specimen"`` — defaults to the ``dyn:``
            namespace).  The input is normalised to full URI form via
            :meth:`NamespaceManager.resolve_prefixed_uri` before the
            ConstraintManager lookup, because ConstraintManager indexes
            by the TTL-declared full URI.
        """
        try:
            self.active_form = form_widget
            # Normalise to full URI form so the ConstraintManager lookup
            # hits. Without this, prefixed shorthand ("dyn:Specimen")
            # silently misses every constraint indexed under the full
            # URI form ("https://…#Specimen").
            self.active_class_uri = str(
                self.ontology_manager.namespace_manager.resolve_prefixed_uri(class_uri)
            )

            # Load constraints for this class AND every ancestor up
            # the rdfs:subClassOf chain. ConstraintManager indexes by
            # exact for_class URI, so a constraint declared on an
            # abstract parent (e.g. ``dyn:SpecimenModel``) would never
            # reach a concrete subclass form (e.g.
            # ``dyn:LatticeManufacturingInstance``) without this walk.
            class_chain = self._collect_class_chain(self.active_class_uri)
            constraints: list = []
            for cls_uri in class_chain:
                constraints.extend(
                    self.constraint_manager.get_constraints_for_class(cls_uri)
                )
            # Stable de-dupe by URI to guard against a constraint
            # landing on both a class and one of its ancestors (paranoia
            # — no current TTL does this, but it's cheap insurance).
            seen: set = set()
            deduped: list = []
            for c in constraints:
                if c.uri in seen:
                    continue
                seen.add(c.uri)
                deduped.append(c)
            constraints = sorted(deduped, key=lambda c: c.priority, reverse=True)
            # Cache the resolved set so ``_evaluate_all_constraints``
            # (initial pass) iterates this list instead of re-querying
            # the ConstraintManager — that exact-URI lookup would skip
            # every ancestor-class constraint we just walked.
            self._active_constraints = constraints
            self._calc_rules_by_target = calculation_rules_by_target(constraints)
            self._touched_calc_targets.clear()
            self._gen_rules_by_target = generation_rules_by_target(constraints)
            self._touched_gen_targets.clear()
            self.logger.info(
                f"Setting up {len(constraints)} constraints for "
                f"{self.active_class_uri} (chain: {len(class_chain)} classes)"
            )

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

    def _collect_class_chain(self, class_uri: str) -> list[str]:
        """Return *class_uri* + every ancestor class via ``rdfs:subClassOf``.

        Walks the ontology graph transitively so constraints declared
        on a parent class (e.g. ``dyn:SpecimenModel``) are picked up
        when the form is for a subclass (e.g.
        ``dyn:LatticeManufacturingInstance``). The walk is bounded by a
        ``visited`` set so cyclic ``subClassOf`` declarations can't
        loop forever (paranoia — owl:Class hierarchies should be a DAG
        but the ontology layer doesn't enforce it).
        """
        graph = getattr(self.ontology_manager, "graph", None)
        if graph is None:
            return [class_uri]
        chain: list[str] = [class_uri]
        visited: set[str] = {class_uri}
        queue: list[URIRef] = [URIRef(class_uri)]
        while queue:
            current = queue.pop()
            for _, _, parent in graph.triples((current, RDFS.subClassOf, None)):
                parent_str = str(parent)
                if parent_str in visited:
                    continue
                # Skip rdfs:subClassOf restrictions (blank-node anonymous
                # superclasses for owl:Restrictions, etc.) — only named
                # parents carry constraints.
                if isinstance(parent, URIRef):
                    visited.add(parent_str)
                    chain.append(parent_str)
                    queue.append(parent)
        return chain

    def _connect_trigger_signal(self, trigger_property: str) -> None:
        """Connect the change-signal on the widget bound to *trigger_property*.

        Delegates widget-type dispatch to
        :func:`widget_values.connect_trigger_signal`.  No-op when the
        property is not in the active form.
        """
        if trigger_property not in self.active_form.form_fields:
            self.logger.debug(f"Trigger property not in form: {trigger_property}")
            return

        widget = self.active_form.form_fields[trigger_property].widget
        connected = widget_values.connect_trigger_signal(
            widget, lambda: self._on_trigger_changed(trigger_property)
        )
        if connected:
            self.logger.debug(
                f"Connected signal for trigger: {trigger_property} "
                f"(widget type: {type(widget).__name__})"
            )

    def _setup_property_display_widgets(self, constraints: list[Constraint]) -> None:
        """
        Create and insert :class:`PropertyDisplayWidget` instances.

        Constraints with ``gui:targetWidget`` are rendered as read-only
        :class:`PropertyDisplayWidget` instances inserted below the
        trigger field's :class:`QGroupBox` in the form layout. The
        trigger-presence checks run before the config/widget are built,
        so a constraint whose trigger isn't on the form costs nothing
        beyond the warning.

        Parameters
        ----------
        constraints : list of Constraint
            All constraints for the active form class — only those with
            a non-empty ``target_widget`` are processed.
        """
        try:
            from ..widgets.base.property_display import PropertyDisplayWidget, PropertyDisplayConfig
        except ImportError:
            self.logger.warning("PropertyDisplayWidget not available, skipping display widget setup")
            return

        self.property_display_widgets.clear()

        # Find constraints with targetWidget (these are property display constraints)
        display_constraints = [c for c in constraints if c.target_widget]

        if not display_constraints:
            return

        self.logger.info(f"Setting up {len(display_constraints)} property display widgets")

        # For each display constraint, create widget and insert into layout
        for constraint in display_constraints:
            try:
                # Find trigger widget to determine where to insert this display widget.
                # Checked before any construction below so a constraint whose trigger
                # isn't on the form costs nothing beyond the warning.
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

    def _find_scroll_content_widget(self) -> QWidget | None:
        """
        Locate the scroll-area content widget inside the active form.

        The form structure is ``form_widget → QVBoxLayout → QScrollArea →
        content widget``; this helper walks that path.

        Returns
        -------
        QWidget or None
            The content widget when found, otherwise ``None``.
        """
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

    def _infer_follow_links(self, properties: list[str]) -> dict[str, list[str]] | None:
        """
        Infer which object-property links must be followed for nested values.

        Material properties (``dyn:hasWaveSpeed``,
        ``dyn:hasElasticModulus``, ``dyn:hasDensity``,
        ``dyn:hasPoissonsRatio``, ``dyn:hasYieldStrength``) live on the
        :class:`dyn:Material` individual, so when populating from a bar
        the ``dyn:hasMaterial`` link must be followed.

        Parameters
        ----------
        properties : list of str
            Property URIs declared on the population constraint.

        Returns
        -------
        dict[str, list[str]] or None
            ``{'dyn:hasMaterial': [matched properties]}`` when at least
            one matches the material patterns, otherwise ``None``.
        """
        # Material properties that typically need hasMaterial followed
        material_property_patterns = [
            'hasWaveSpeed', 'WaveSpeed',
            'hasElasticModulus', 'ElasticModulus',
            'hasDensity', 'Density',
            'hasPoissonsRatio', 'PoissonsRatio',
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

    def _on_trigger_changed(self, trigger_property: str) -> None:
        """
        Re-evaluate every constraint that depends on *trigger_property*.

        Invoked from the change-signal callback wired in
        :meth:`_connect_trigger_signal`.  Sorts the affected constraints
        by descending priority before dispatch so high-priority rules
        run first.

        Parameters
        ----------
        trigger_property : str
            URI of the property whose widget value just changed.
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

            self._evaluation_depth += 1
            try:
                self._run_rules_for(trigger_property)
            finally:
                self._evaluation_depth -= 1
            # The outermost change (a user edit, or one programmatic set)
            # settles the calculated fields its rules touched.
            if self._evaluation_depth == 0 and not self._in_full_pass:
                self._settle_calculations()
                self._settle_generations()

        except Exception as e:
            self.logger.error(f"Error handling trigger change: {e}", exc_info=True)
            self._record_error(trigger_property, str(e))

    def _run_rules_for(self, trigger_property: str) -> None:
        """Evaluate every rule *trigger_property* feeds, in descending priority."""
        constraints = self.constraints_by_trigger.get(trigger_property, [])
        self.logger.debug(f"Found {len(constraints)} constraints for this trigger")
        # Higher priorities run first; lower ones run last and can override.
        for constraint in sorted(constraints, key=lambda c: c.priority, reverse=True):
            self._evaluate_constraint(constraint)

    def run_full_pass(self) -> None:
        """
        Re-run every rule of the active form once, in priority order.

        The deterministic settle :meth:`OntologyFormBuilder.set_form_data`
        runs after loading a record (still in loading mode, so a loaded
        generated ID is kept): the form then ends in the state the rules
        give the loaded values, whatever order the record's keys arrived
        in.  A stored calculated value ends equal to the recomputed one
        (or cleared when its inputs are missing), and a read-only
        populated field ends on its source's value (a batch's material
        wins over a different stored material, by rule order).  It is the
        pass the form runs when it is built, and the pass
        :class:`RuleEvaluator` replays for the save gate.  No-op before
        :meth:`setup_dependencies`.
        """
        if self.active_form is None:
            return
        self._evaluate_all_constraints()

    def reapply_filters(self) -> None:
        """
        Re-run only the active form's filter rules against its current trigger values.

        After a catalog refresh refilled the form's dropdowns with their
        full range (see :func:`reapply_filters_on_open_forms`): a filter
        whose condition holds narrows its fields again
        (:meth:`_action_filter`), one whose condition fails restores
        them unfiltered (:meth:`_action_clear_filter`), as
        :meth:`_evaluate_constraint` would.  The rule's other operations
        are not run: a full pass (:meth:`run_full_pass`) would also
        regenerate IDs and re-populate fields the user may have edited.
        No-op without a form, or once that form's widget is deleted.
        """
        if self.active_form is None or sip.isdeleted(self.active_form):
            return
        # Set with active_form by setup_dependencies, unless setup failed midway.
        for constraint in getattr(self, "_active_constraints", []):
            if not constraint.has_filter_op():
                continue
            trigger_values = self._get_trigger_values(constraint)
            if self._evaluate_condition(
                trigger_values, constraint.when_values, constraint.trigger_logic,
            ):
                self._action_filter(constraint, trigger_values)
            else:
                self._action_clear_filter(constraint)

    def _evaluate_all_constraints(self) -> None:
        """Evaluate every constraint once, then settle every calculated field.

        Uses the cached ``_active_constraints`` list populated by
        :meth:`setup_dependencies` — that list already walks the
        ``rdfs:subClassOf`` chain so ancestor-class constraints are
        included. Re-querying the ConstraintManager here would skip
        them (exact-URI lookup).  While the pass runs, a population
        whose trigger is empty leaves its fields alone (a full pass is
        not a user clearing the trigger), as :class:`RuleEvaluator`
        does for a stored record.
        """
        try:
            all_constraints = getattr(self, "_active_constraints", None)
            if all_constraints is None:
                # Defensive: fall back to the exact lookup if setup
                # didn't populate the cache (shouldn't happen in normal
                # flow but keeps the method standalone-callable).
                all_constraints = self.constraint_manager.get_constraints_for_class(
                    self.active_class_uri
                )

            was_full_pass = self._in_full_pass
            self._in_full_pass = True
            self._evaluation_depth += 1
            try:
                for constraint in all_constraints:
                    self._evaluate_constraint(constraint)
            finally:
                self._evaluation_depth -= 1
                self._in_full_pass = was_full_pass
            self._settle_calculations(all_targets=True)
            self._settle_generations(all_targets=True)

        except Exception as e:
            self.logger.error(f"Error evaluating all constraints: {e}", exc_info=True)

    def _evaluate_constraint(self, constraint: Constraint) -> None:
        """
        Evaluate a single constraint and apply its operations.

        Population operations always execute (so clearing the trigger
        also clears populated fields).  Other operations run only when
        the trigger condition is met; visibility constraints that
        manage one direction only also receive the inverse on
        condition-not-met.  A calculation is not run here: the rule's
        target is marked for :meth:`_settle_calculations`, which runs
        once the outermost change is done, whatever the condition.
        Trigger values come from :meth:`_get_trigger_values`, so a
        trigger the rules hid reads as unset.

        Parameters
        ----------
        constraint : Constraint
            The constraint to evaluate.
        """
        try:
            # Track constraint evaluation
            self._constraint_evaluation_counts[constraint.uri] += 1

            # Get trigger values (hidden triggers unset)
            trigger_values = self._get_trigger_values(constraint)
            if constraint.has_calculation_op():
                self._touched_calc_targets.add(constraint.calculation_target)
            if constraint.has_generation_op():
                self._touched_gen_targets.add(constraint.generation_target)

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

    def _get_trigger_values(self, constraint: Constraint) -> dict[str, Any]:
        """
        Snapshot the current widget values of *constraint*'s triggers.

        Delegates to :func:`rule_evaluator.rule_trigger_values`, the
        read the headless evaluator uses too.  Triggers not present in
        the active form are silently dropped (a constraint may declare
        triggers that no longer have widgets after a form refactor).  A
        trigger whose widget the rules hid reads as ``None`` (unset),
        unless *constraint* governs that field's own visibility: a
        hidden field keeps its value but does not drive other rules.

        Parameters
        ----------
        constraint : Constraint
            The rule whose ``gui:triggers`` are read.

        Returns
        -------
        dict[str, Any]
            Property URI → current widget value (``None`` when hidden).
        """
        fields = self.active_form.form_fields
        return rule_trigger_values(
            constraint,
            read=lambda uri: self._extract_widget_value(fields[uri].widget),
            on_form=lambda uri: uri in fields,
            is_hidden=self._is_field_hidden,
        )

    def _is_field_hidden(self, field_uri: str) -> bool:
        """Return whether the rules hid *field_uri*'s widget.

        The widget's explicit hidden state
        (:func:`~dynamat.gui.core.data_handler.is_rule_hidden`), not
        ``not isVisible()``: a form not yet shown reports every widget
        invisible.  The rules are the only code that hides a form field.
        """
        field = self.active_form.form_fields.get(field_uri) if self.active_form else None
        return field is not None and is_rule_hidden(field.widget)

    def _evaluate_condition(self, trigger_values: dict[str, Any],
                            when_values: list[str],
                            trigger_logic: TriggerLogic | None) -> bool:
        """Evaluate whether constraint trigger condition is met.

        Thin wrapper threading the active ontology graph into the pure
        :func:`condition_evaluator.evaluate_condition` for class-membership
        comparisons.
        """
        return condition_evaluator.evaluate_condition(
            trigger_values, when_values, trigger_logic, self.ontology_manager.graph
        )

    def _is_instance_of_class(self, instance_uri: str, class_uri: str) -> bool:
        """Return True if *instance_uri* is a member of *class_uri*."""
        return condition_evaluator.is_instance_of_class(
            self.ontology_manager.graph, instance_uri, class_uri
        )

    # ============================================================================
    # OPERATION APPLICATION
    # ============================================================================

    def _apply_operations(self, constraint: Constraint, trigger_values: dict[str, Any],
                          skip_population: bool = False) -> list[str]:
        """
        Dispatch every operation declared on a matched constraint.

        Operations run in this order: visibility, generation,
        population, filtering.  Each non-trivial dispatch increments
        the matching counter in :attr:`_operation_execution_counts`.
        The calculation is settled later (:meth:`_settle_calculations`).

        Parameters
        ----------
        constraint : Constraint
            Constraint whose operations should be applied.
        trigger_values : dict[str, Any]
            Current trigger-property values, forwarded to operations
            that need them (generation, population, filtering).
        skip_population : bool, optional
            When ``True``, the population step is skipped — used by
            :meth:`_evaluate_constraint` because population is already
            executed unconditionally upstream.

        Returns
        -------
        list of str
            Names of operations that ran (e.g. ``['visibility',
            'calculation']``).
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

        # 2. Calculation: settled once the outermost change is done
        # (_settle_calculations), so rules sharing a target cannot clear
        # each other's result mid-pass.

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
        Return whether inverse ops should fire when the condition fails.

        Two cases qualify:

        1. Visibility constraints that manage exactly one direction
           (XOR of ``show_fields`` and ``hide_fields``).  Constraints
           with both directions are "complete" — they explicitly
           define the visibility state on both branches — so
           inversion is suppressed to avoid conflicts on mutually
           exclusive constraints (e.g. shape selection).
        2. Filter constraints (``gui:applyToFields`` +
           ``gui:excludeClass`` / ``gui:filterByClass``).  Without an
           inverse, a filter applied once would persist forever — e.g.
           dropping Monolithic from the Structure dropdown when
           Composite is picked, then never restoring it when the
           material switches back to a non-composite.  The inverse
           repopulates the combo unfiltered.

        Parameters
        ----------
        constraint : Constraint
            Constraint whose inverse-applicability is being checked.

        Returns
        -------
        bool
            ``True`` when the constraint has a single-direction
            visibility op or a filter op.
        """
        if constraint.has_filter_op():
            return True

        if not constraint.has_visibility_ops():
            return False

        # Check if constraint has both show and hide operations
        has_show = constraint.show_fields is not None and len(constraint.show_fields) > 0
        has_hide = constraint.hide_fields is not None and len(constraint.hide_fields) > 0

        # Only apply inverse if constraint has EITHER show OR hide, but not both
        return has_show != has_hide  # XOR: True if only one is True

    def _apply_inverse_operations(self, constraint: Constraint) -> list[str]:
        """
        Apply inverse operations when condition is not met.

        Two inverses are supported:

        - **Visibility**: ``show`` ↔ ``hide`` (calculations and
          generations have no meaningful inverse and are skipped).
        - **Filter**: re-populate the ``apply_to_fields`` combos
          unfiltered (no ``exclude_classes`` / ``filter_by_classes``),
          so filters don't persist after their trigger condition
          becomes false.

        Parameters
        ----------
        constraint : Constraint
            Constraint whose inverse should fire.

        Returns
        -------
        list of str
            Operation labels that ran (``visibility_inverse`` and/or
            ``filter_inverse``); empty when nothing applied.
        """
        operations_performed = []

        # Invert visibility operations
        if constraint.has_visibility_ops():
            if constraint.show_fields:
                self._action_hide_fields(constraint.show_fields)
            if constraint.hide_fields:
                self._action_show_fields(constraint.hide_fields)
            operations_performed.append("visibility_inverse")

        # Invert filter operations — repopulate combos without filters
        if constraint.has_filter_op():
            self._action_clear_filter(constraint)
            operations_performed.append("filter_inverse")

        return operations_performed

    def _action_clear_filter(self, constraint: Constraint) -> None:
        """
        Restore unfiltered combo population for the constraint's
        ``apply_to_fields``.

        Counterpart to :meth:`_action_filter`.  Called from
        :meth:`_apply_inverse_operations` when the constraint's
        condition no longer holds — e.g. the user switched from a
        Composite material back to a monolithic material, so the
        Structure dropdown must regain the Monolithic option.

        Parameters
        ----------
        constraint : Constraint
            Filter constraint whose ``apply_to_fields`` combos should
            be repopulated from their full range class.
        """
        try:
            target_fields = constraint.apply_to_fields if constraint.apply_to_fields is not None else []

            for field_uri in target_fields:
                widget_info = self.active_form.form_fields.get(field_uri)
                if not widget_info:
                    continue

                widget = widget_info.widget
                if not isinstance(widget, QComboBox):
                    continue

                prop_metadata = widget_info.property_metadata
                if not prop_metadata or not hasattr(prop_metadata, 'range_class'):
                    continue

                self._repopulate_combo_with_filter(
                    widget=widget,
                    range_class=prop_metadata.range_class,
                    exclude_classes=None,
                    filter_by_classes=None,
                    is_required=prop_metadata.is_required,
                )

                self.logger.info(f"Cleared filter on {field_uri}")

        except Exception as e:
            self.logger.error(f"Clear-filter operation failed: {e}", exc_info=True)
            self._record_error(constraint.uri, str(e))

    def _action_show_fields(self, field_uris: list[str]) -> None:
        """Show every field whose URI is in *field_uris*."""
        for field_uri in field_uris:
            self._set_field_visibility(field_uri, True)
        self.logger.debug(f"Showing {len(field_uris)} fields")

    def _action_hide_fields(self, field_uris: list[str]) -> None:
        """Hide every field whose URI is in *field_uris*."""
        for field_uri in field_uris:
            self._set_field_visibility(field_uri, False)
        self.logger.debug(f"Hiding {len(field_uris)} fields")

    def _settle_calculations(self, *, all_targets: bool = False) -> None:
        """
        Settle calculated fields once a change (or a full pass) is done.

        A calculated field is tied to its inputs.  Per target, in rule
        order: a target the rules hid is cleared (and recomputed when it
        is shown again, since showing it marks it); otherwise the last
        rule (descending ``gui:priority``) whose condition holds and
        whose inputs all resolve writes it (:meth:`_action_calculate`);
        with no such rule the target is cleared
        (:meth:`_clear_calculation_target`).  A rule whose inputs are
        missing therefore never clears a value another rule for the same
        target wrote (``gui:specimen_c005`` / ``c007`` / ``c009`` share
        ``dyn:hasOriginalCrossSection``), and a rule whose condition
        short-circuits on an empty trigger (``gui:bar_c001`` with the
        diameter cleared) still leaves its target cleared.  The same
        settlement :class:`RuleEvaluator` applies to a stored record.

        Parameters
        ----------
        all_targets : bool, optional
            ``True`` after a full pass: settle every calculated field
            of the form, in loading mode too.  ``False`` (after one
            change): settle the targets of the rules that change
            evaluated, or whose visibility it changed; skipped in
            loading mode, where the load's final full pass settles them.
        """
        if self._settling or self.active_form is None:
            return
        if self._loading_mode and not all_targets:
            return
        if all_targets:
            targets = list(self._calc_rules_by_target)
        else:
            targets = [t for t in self._calc_rules_by_target if t in self._touched_calc_targets]
        self._touched_calc_targets.clear()
        self._settling = True
        try:
            for target in targets:
                try:
                    self._settle_target(target)
                except Exception as e:
                    self.logger.error(f"Settling {target} failed: {e}", exc_info=True)
                    self._record_error(target, str(e))
        finally:
            self._settling = False

    def _settle_target(self, target: str) -> None:
        """Write or clear one calculated field (see :meth:`_settle_calculations`)."""
        field = self.active_form.form_fields.get(target)
        if field is None:
            return
        if is_rule_hidden(field.widget):
            self._clear_calculation_target(target)
            return
        winner: tuple[Constraint, dict[str, float]] | None = None
        for rule in self._calc_rules_by_target.get(target, []):
            try:
                met = self._evaluate_condition(
                    self._get_trigger_values(rule), rule.when_values, rule.trigger_logic,
                )
            except ValueError:
                continue    # count mismatch: logged when the pass evaluated the rule
            if not met:
                continue
            inputs = self._resolve_calculation_inputs(rule.calculation_inputs)
            if inputs is not None:
                winner = (rule, inputs)
        if winner is None:
            self._clear_calculation_target(target)
            self.logger.debug(f"Cleared {target}: no applicable rule with resolved inputs")
            return
        self._action_calculate(winner[0], winner[1])
        self._operation_execution_counts['calculation'] += 1

    def _settle_generations(self, *, all_targets: bool = False) -> None:
        """
        Clear a generated field whose generation rule no longer applies.

        A generated value follows its inputs, as a calculated one does
        (decided 2026-10-09): once a change is done, a generation target
        whose rules' conditions all fail (the material is back to the
        placeholder, e.g. after the batch that populated it is cleared)
        is cleared.  A rule whose condition holds already rendered, or
        cleared, the target inline (:meth:`_action_generate`).

        Never in loading mode, the full pass included: a loaded record's
        stored ID is kept even when its material is absent.  Never on a
        locked target (:meth:`_is_field_locked`): the specimen form locks
        the ID of a loaded or saved specimen, which is immutable.

        Parameters
        ----------
        all_targets : bool, optional
            ``True`` after a full pass (every generated field of the
            form); ``False`` after one change (the targets of the rules
            it evaluated).
        """
        targets = (list(self._gen_rules_by_target) if all_targets
                   else [t for t in self._gen_rules_by_target if t in self._touched_gen_targets])
        self._touched_gen_targets.clear()
        if self._loading_mode or self.active_form is None:
            return
        for target in targets:
            if target not in self.active_form.form_fields or self._is_field_locked(target):
                continue
            applies = False
            for rule in self._gen_rules_by_target[target]:
                try:
                    if self._evaluate_condition(
                        self._get_trigger_values(rule), rule.when_values, rule.trigger_logic,
                    ):
                        applies = True
                except ValueError:
                    continue    # count mismatch: logged when the pass evaluated the rule
            if not applies:
                self._reset_widget_to_default(target)
                self.logger.debug(f"Cleared {target}: no generation rule applies")

    def _is_field_locked(self, field_uri: str) -> bool:
        """Return whether the widget bound to *field_uri* is read-only (locked)."""
        field = self.active_form.form_fields.get(field_uri) if self.active_form else None
        return field is not None and widget_values.is_widget_read_only(field.widget)

    def _action_calculate(
        self, constraint: Constraint, input_values: dict[str, float] | None = None,
    ) -> None:
        """
        Run a calculation, propagate uncertainty, write to target widget.

        Resolves all inputs (flat URIs and nested tuples) into SI
        values, extracts uncertainties from
        :class:`QuantityValueWidget` inputs (also in SI), invokes
        :meth:`CalculationEngine.calculate_with_uncertainty`, then
        converts the SI result and uncertainty back to the target
        property's display unit before writing. The target widget's
        decimal count is set from the display value's magnitude
        (:func:`~dynamat.ontology.core.precision.decimals_for`) so it keeps at least 6 significant
        figures regardless of unit.  The value itself is rounded to those decimals
        (:func:`~dynamat.ontology.core.precision.round_calculated`), the
        rounding :class:`~dynamat.ontology.rules.RuleEvaluator` applies
        headless, so a form and a headless service store the same number.  A point-value target is then
        marked ``dc:source "Computed"``
        (:func:`widget_values.set_widget_source`); the widget drops the
        mark again if the user edits the value by hand.

        When an input does not resolve (missing, zero, empty or hidden;
        see :meth:`_resolve_calculation_inputs`) the target is cleared
        (:meth:`_clear_calculation_target`) instead of keeping the
        previous, now stale, result.  In loading mode the target is left
        alone: the inputs of a record being loaded may arrive after it,
        and the load's final full pass settles it.

        The rule pass reaches this through :meth:`_settle_calculations`,
        which passes the inputs it already resolved for the winning rule.

        Parameters
        ----------
        constraint : Constraint
            Constraint with ``calculation_function``,
            ``calculation_inputs``, and ``calculation_target`` set.
        input_values : dict of str to float or None, optional
            Inputs already resolved to SI; ``None`` resolves them here.
        """
        try:
            # Resolve all inputs (flat and nested) into SI values
            if input_values is None:
                input_values = self._resolve_calculation_inputs(constraint.calculation_inputs)

            if input_values is None:
                # A derived value is a function of its inputs: with one
                # missing, zero or empty, the previous result is stale.
                # While a record loads, an input may simply not have
                # arrived yet, so the loaded target is left alone (the
                # input's own load re-runs this rule).
                if self._loading_mode:
                    self.logger.debug(
                        f"Skipping calculation {constraint.calculation_function}: "
                        f"inputs unresolved while loading, target kept"
                    )
                    return
                self._clear_calculation_target(constraint.calculation_target)
                self.logger.debug(
                    f"Cleared {constraint.calculation_target}: "
                    f"{constraint.calculation_function} inputs unresolved"
                )
                return

            # Extract uncertainties from QV input widgets (SI units)
            input_uncertainties = self._resolve_input_uncertainties(constraint.calculation_inputs)

            # Perform calculation with uncertainty propagation (engine works in SI)
            result, abs_uncertainty = self.calculation_engine.calculate_with_uncertainty(
                constraint.calculation_function, input_values, input_uncertainties
            )

            if result is not None:
                # Resolve the display unit for the target widget.  When
                # the target kind is a power of the inputs' shared kind
                # (Length -> Area), the unit follows the input widgets'
                # runtime selection: equal units -> that unit squared,
                # mixed units -> SI (see _POWER_COMPOSITIONS docblock at
                # module top).  Otherwise the target property's static
                # dyn:hasUnit applies.
                derived_unit = self._derive_compositional_target_unit(constraint)
                if derived_unit is not None:
                    display_result = self.ontology_manager.domain_queries.convert_si_to_unit(
                        result, derived_unit
                    )
                    self._set_widget_unit(constraint.calculation_target, derived_unit)
                else:
                    display_result = self._convert_result_to_target_unit(
                        result, constraint.calculation_target
                    )

                # Widen the target's decimal count to follow the display
                # value's magnitude (both branches: a later calculation in
                # e.g. square millimetres restores the default 6 decimals).
                self._set_widget_decimals(
                    constraint.calculation_target, decimals_for(display_result)
                )

                # Set result in target field, held as the spinbox holds it
                # (round_calculated: the headless RuleEvaluator's rounding).
                self._set_widget_value(constraint.calculation_target,
                                       round_calculated(display_result))

                # Propagate uncertainty to target widget (same unit conversion)
                if abs_uncertainty is not None and abs_uncertainty > 0:
                    if derived_unit is not None:
                        display_uncertainty = (
                            self.ontology_manager.domain_queries.convert_si_to_unit(
                                abs_uncertainty, derived_unit
                            )
                        )
                    else:
                        display_uncertainty = self._convert_result_to_target_unit(
                            abs_uncertainty, constraint.calculation_target
                        )
                    self._set_widget_uncertainty(constraint.calculation_target, display_uncertainty)
                else:
                    # Clear uncertainty when inputs have none
                    self._set_widget_uncertainty(constraint.calculation_target, 0.0)

                # The engine, not the user, produced this value.
                self._set_widget_source(constraint.calculation_target, COMPUTED_SOURCE)

                self.logger.info(
                    f"Calculation result: {constraint.calculation_function} = {result} (SI) "
                    f"-> {display_result} (display) -> {constraint.calculation_target}"
                    f"{f' [unit={derived_unit}]' if derived_unit else ''}"
                    f"{f', uncertainty={abs_uncertainty:.6g}' if abs_uncertainty else ''}"
                )
        except Exception as e:
            self.logger.error(f"Calculation failed: {e}", exc_info=True)
            self._record_error(constraint.uri, str(e))

    def _resolve_calculation_inputs(self, inputs: list) -> dict[str, float] | None:
        """
        Resolve every calculation input to an SI float.

        Two input shapes are supported:

        - **Flat str (URI)** — read the form widget bound to that URI
          and convert its value to SI via the property's
          ``dyn:hasUnit``.
        - **Nested tuple** — ``(form_field, ...path..., param_name)``;
          follow object-property links from the selected individual.

        Parameters
        ----------
        inputs : list
            List mixing flat property URIs (``str``) and nested tuples.

        Returns
        -------
        dict[str, float] or None
            Param name → SI value, or ``None`` if any input cannot be
            resolved (upstream the calculation is skipped and its target
            cleared, except in loading mode).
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

    def _resolve_flat_input(self, property_uri: str) -> tuple[str, float] | None:
        """
        Resolve a flat form-field input to ``(param_name, si_value)``.

        Reads the widget value, looks up the property's
        ``dyn:hasUnit``, and converts to SI.  Returns ``None`` when the
        widget is missing, empty, zero, or non-numeric — the caller
        treats ``None`` as "skip the calculation and clear its target".
        A bounds corridor (a
        :class:`~dynamat.gui.widgets.base.measurement_widget.MeasurementWidget`
        whose :meth:`getData` dict has no ``'value'`` key, e.g.
        ``pattern == "bounds"``) has no single scalar to flatten to, so
        it logs a warning naming the property and also returns
        ``None`` — the write-side mirror of this refusal lives in
        :func:`dynamat.gui.dependencies.widget_values.set_widget_value`.
        A field the rules hid does not resolve either: its value is
        ignored while hidden.
        """
        if property_uri not in self.active_form.form_fields:
            self.logger.debug(f"Flat input {property_uri} not in form fields")
            return None
        if self._is_field_hidden(property_uri):
            self.logger.debug(f"Flat input {property_uri} is hidden")
            return None

        field = self.active_form.form_fields[property_uri]
        raw_value = self._extract_widget_value(field.widget)

        if raw_value is None or raw_value == "" or raw_value == 0:
            self.logger.debug(f"Flat input {property_uri} has no value")
            return None

        # Handle QuantityValueWidget dict values
        if isinstance(raw_value, dict):
            if 'value' not in raw_value:
                # A bounds corridor's getData() dict has no scalar
                # 'value' key by design (lower_bound / upper_bound
                # instead) — it cannot be flattened to one number.
                self.logger.warning(
                    f"Flat input {property_uri} is a "
                    f"{raw_value.get('pattern', 'non-scalar')!r} corridor "
                    "and cannot be used as a scalar calculation input"
                )
                return None
            raw_value = raw_value.get('value', raw_value)

        try:
            numeric_value = float(raw_value)
        except (ValueError, TypeError):
            self.logger.debug(f"Flat input {property_uri} not numeric: {raw_value}")
            return None

        # Convert to SI.  When the source widget is a measurement widget
        # exposing a currently-selected unit, honour that selection — this
        # lets a user enter measurements in their preferred unit (e.g.
        # diameter in ``unit:IN``) without editing the property's
        # ``dyn:hasUnit`` annotation.  Falls back to the property's static
        # storage unit for other widgets or when the combo has no data.
        widget_unit = self._extract_widget_unit(property_uri)
        if widget_unit:
            si_value = self.ontology_manager.domain_queries.convert_value_to_si(
                numeric_value, widget_unit
            )
        else:
            si_value = self._convert_to_si(numeric_value, property_uri)

        # Use URI local name as param name
        param_name = NamespaceManager.extract_local_name(property_uri)
        self.logger.debug(f"Flat input resolved: {param_name} = {si_value} (SI)")
        return (param_name, si_value)

    def _resolve_nested_input(self, path_tuple: tuple) -> tuple[str, float] | None:
        """
        Resolve a nested-property-path input to ``(param_name, si_value)``.

        Path tuple shape is ``(form_field_uri, *intermediate_props,
        param_name_str)``:

        - First element — form-field URI used to fetch the selected
          individual.
        - Middle elements — property URIs forming the resolution path
          (each step follows the URI value to the next individual).
        - Last element — string literal param name handed to the calc.

        Example:
        ``("dyn:hasStrikerBar", "dyn:hasLength", "striker_length")``
        reads the selected striker-bar individual, queries its
        ``dyn:hasLength``, and returns ``("striker_length", si_value)``.
        Returns ``None`` when nothing is selected (the placeholder) or
        the form field is hidden.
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

        if self._is_field_hidden(form_field_uri):
            self.logger.debug(f"Nested input form field {form_field_uri} is hidden")
            return None

        field = self.active_form.form_fields[form_field_uri]
        individual_uri = self._extract_widget_value(field.widget)

        if (not individual_uri or not str(individual_uri).strip()
                or condition_evaluator.is_placeholder(individual_uri)):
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

    def _get_property_unit(self, property_uri: str) -> str | None:
        """Read ``dyn:hasUnit`` for a property via the domain-queries façade.

        Delegates to
        :meth:`DomainQueries.get_property_unit`, which emits a
        one-shot warning on missing annotations.
        """
        return self.ontology_manager.domain_queries.get_property_unit(property_uri)

    def _convert_to_si(self, value: float, property_uri: str) -> float:
        """Convert *value* from the property's storage unit to SI.

        Delegates to :meth:`DomainQueries.convert_property_to_si`.
        Returns *value* unchanged when the property has no
        ``dyn:hasUnit`` annotation (the domain query logs a one-shot
        warning in that case).
        """
        return self.ontology_manager.domain_queries.convert_property_to_si(
            value, property_uri
        )

    def _convert_result_to_target_unit(self, si_value: float, target_property_uri: str) -> float:
        """Convert *si_value* back to the target property's display unit.

        Delegates to :meth:`DomainQueries.convert_property_from_si`.
        """
        return self.ontology_manager.domain_queries.convert_property_from_si(
            si_value, target_property_uri
        )

    def _derive_compositional_target_unit(self, constraint: Constraint) -> str | None:
        """Derive the display unit for a power-composed calculation result.

        Kind-gated (see ``_POWER_COMPOSITIONS`` at module top): applies
        only when the target property's ``qudt:hasQuantityKind`` is a
        registered power of the kind shared by every flat input.
        Nested-tuple inputs are ignored.

        Parameters
        ----------
        constraint : Constraint
            Calculation constraint; reads ``calculation_target`` and the
            flat (``str``) entries of ``calculation_inputs``.

        Returns
        -------
        str or None
            When every flat input widget shows the same unit, the QUDT
            unit whose multiplier is that unit's raised to the power
            (``unit:IN`` -> ``unit:IN2``).  When they show different
            units, the target kind's SI unit (``unit:M2``).  ``None``
            when the rule is not a power composition, there is no flat
            input, an input widget exposes no unit, or QUDT has no
            match; the caller then uses the target's static
            ``dyn:hasUnit``.
        """
        domain_queries = self.ontology_manager.domain_queries
        flat_inputs = [i for i in constraint.calculation_inputs or [] if isinstance(i, str)]
        if not flat_inputs or not constraint.calculation_target:
            return None

        try:
            target_kind = domain_queries.get_property_quantity_kind(
                constraint.calculation_target
            )
            input_kinds = {
                domain_queries.get_property_quantity_kind(uri) for uri in flat_inputs
            }
            if len(input_kinds) != 1:
                return None
            power = _POWER_COMPOSITIONS.get((input_kinds.pop(), target_kind))
            if power is None:
                return None

            input_units = [self._extract_widget_unit(uri) for uri in flat_inputs]
            if not all(input_units):
                return None
            distinct_units = {NamespaceManager.normalize_qudt_uri(u) for u in input_units}
            if len(distinct_units) == 1:
                return domain_queries.find_compositional_unit(
                    distinct_units.pop(), target_kind, power=power
                )
            # Mixed input units have no single composed unit; show SI.
            return domain_queries.get_si_unit_for_quantity_kind(target_kind)
        except Exception as exc:
            self.logger.debug(
                f"Compositional unit derivation failed for "
                f"{constraint.calculation_function} -> "
                f"{constraint.calculation_target}: {exc}"
            )
            return None

    def _resolve_input_uncertainties(self, inputs: list) -> dict[str, float]:
        """
        Extract absolute uncertainties from QV inputs, converted to SI.

        Only flat URI inputs are checked — nested tuple inputs reference
        individual properties which carry no widget-level uncertainty.

        Parameters
        ----------
        inputs : list
            Mixed list of flat property URI strings and nested tuples.

        Returns
        -------
        dict[str, float]
            Param name (URI local name) → SI absolute uncertainty.  Only
            inputs whose widget is a :class:`QuantityValueWidget` with a
            non-zero uncertainty are included.
        """
        QuantityValueWidget = widget_values.QuantityValueWidget

        uncertainties = {}
        for inp in inputs:
            if isinstance(inp, tuple):
                continue  # Nested inputs: no widget uncertainty

            if inp not in self.active_form.form_fields:
                continue

            field = self.active_form.form_fields[inp]
            widget = field.widget

            # Point-only: the uncertainty spinbox exists only on the
            # point value; a bounds corridor input contributes none.
            if isinstance(widget, QuantityValueWidget):
                unc = widget.uncertainty_spinbox.value()
                if unc > 0:
                    # Honour the widget's currently-selected unit when
                    # present, mirroring _resolve_flat_input — otherwise
                    # uncertainty would be converted from the property's
                    # static dyn:hasUnit even though the value was read
                    # back from a user-chosen unit.
                    widget_unit = widget_values.extract_widget_unit(widget)
                    if widget_unit:
                        si_unc = self.ontology_manager.domain_queries.convert_value_to_si(
                            unc, widget_unit
                        )
                    else:
                        si_unc = self._convert_to_si(unc, inp)
                    param_name = NamespaceManager.extract_local_name(inp)
                    uncertainties[param_name] = si_unc

        return uncertainties

    def _set_widget_uncertainty(self, property_uri: str, uncertainty: float) -> None:
        """Set absolute uncertainty on the QV widget bound to *property_uri*.

        No-op when the target is not a :class:`QuantityValueWidget`,
        including a bounds corridor (point-only; see
        :func:`widget_values.set_widget_uncertainty`).
        """
        field = self.active_form.form_fields.get(property_uri)
        if field is not None:
            widget_values.set_widget_uncertainty(field.widget, uncertainty)

    def _set_widget_source(self, property_uri: str, source: str | None) -> None:
        """Set the ``dc:source`` slot on the QV widget bound to *property_uri*.

        No-op when the target is not a :class:`QuantityValueWidget`
        (point-only; see :func:`widget_values.set_widget_source`).
        """
        field = self.active_form.form_fields.get(property_uri)
        if field is not None:
            widget_values.set_widget_source(field.widget, source)

    def _clear_calculation_target(self, property_uri: str) -> None:
        """Empty a calculation target whose inputs no longer resolve.

        The value goes back to the widget default
        (:func:`widget_values.reset_widget_to_default`: 0.0 at the
        spinbox minimum, which ``FormDataHandler`` treats as unfilled, so
        nothing is saved), the propagated uncertainty to 0 and the
        ``"Computed"`` source mark is dropped.  The unit is kept.
        """
        self._reset_widget_to_default(property_uri)
        self._set_widget_uncertainty(property_uri, 0.0)
        self._set_widget_source(property_uri, None)

    def _action_generate(self, constraint: Constraint, trigger_values: dict[str, Any]) -> None:
        """Render the constraint's generation template into its target widget.

        Suppressed when :attr:`_loading_mode` is active so loaded
        values survive form rehydration, and when the target is locked
        (the specimen form locks a loaded or saved specimen's ID, which
        is immutable).  Delegates the material-code → sequence → render
        flow to :meth:`GenerationEngine.generate_with_material_code`; the
        material URI is pulled from *trigger_values* via
        :func:`_extract_kwarg`, matching any key whose name contains
        ``Material``.  When no value can be rendered (no material, a
        placeholder, a material without a code) the target is cleared:
        a generated value follows its inputs (see
        :meth:`_settle_generations`).
        """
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

            if self._is_field_locked(constraint.generation_target):
                self.logger.debug(
                    f"Skipping generation for {constraint.generation_target} (locked)"
                )
                return

            # Find the material URI in the inputs dict (any key whose name contains 'Material').
            material_uri = _extract_kwarg(inputs, 'Material')
            if material_uri is not None and condition_evaluator.is_placeholder(material_uri):
                material_uri = None

            result = (
                self.generation_engine.generate_with_material_code(
                    constraint.generation_template, material_uri,
                )
                if material_uri else None
            )

            if result is None:
                self.logger.warning(
                    f"Generation produced no value for {constraint.generation_target} "
                    f"(material_uri={material_uri!r}); cleared"
                )
                self._reset_widget_to_default(constraint.generation_target)
                return

            # Set result in target field
            self._set_widget_value(constraint.generation_target, result)
            self.logger.info(
                f"Generation result: '{result}' -> {constraint.generation_target}"
            )
        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            self._record_error(constraint.uri, str(e))

    def _action_filter(self, constraint: Constraint, trigger_values: dict[str, Any]) -> None:
        """
        Filter ObjectProperty dropdown choices by class membership.

        Only :class:`QComboBox` widgets in ``constraint.apply_to_fields``
        are touched.  Each combo is repopulated from the property's
        range class minus any individuals matching
        ``constraint.exclude_classes`` (and, when set, restricted to
        individuals matching ``constraint.filter_by_classes``).

        Parameters
        ----------
        constraint : Constraint
            Filter constraint with ``apply_to_fields``,
            ``exclude_classes``, and ``filter_by_classes`` populated.
        trigger_values : dict[str, Any]
            Current trigger values; unused today, kept for signature
            consistency with sibling action methods.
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
                prop_metadata = widget_info.property_metadata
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

    def _action_populate(self, constraint: Constraint, trigger_values: dict[str, Any]) -> None:
        """
        Populate fields from the trigger individual's properties.

        Queries the ontology for the selected individual's properties
        (following ``dyn:hasMaterial`` via :meth:`_query_nested_properties`
        when needed) and writes the values into either regular form
        fields or a :class:`PropertyDisplayWidget`.  When the trigger is
        cleared (empty, the placeholder, or hidden by another rule),
        populated fields are reset to their defaults and re-enabled (any
        prior ``make_read_only`` is lifted).  During a full pass
        (:meth:`run_full_pass`, the initial pass) an empty trigger
        leaves the fields alone instead: a pass over loaded values is
        not a user clearing the trigger, and the fields may hold what
        the user entered.

        Parameters
        ----------
        constraint : Constraint
            Population constraint with ``populate_fields``,
            ``make_read_only``, and optional ``target_widget``.
        trigger_values : dict[str, Any]
            Current trigger values — must contain the selected
            individual URI under the constraint's first trigger.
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
                not selected_individual_uri
                or condition_evaluator.is_placeholder(selected_individual_uri)
            )

            # Check if this is a PropertyDisplayWidget constraint
            is_display_widget = constraint.target_widget is not None

            if is_placeholder:
                self.logger.debug("No individual selected for population")

                if self._in_full_pass:
                    # A full pass replays settled values; nothing was cleared.
                    return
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

                        # Track if this is a trigger property for any constraint
                        if self._is_trigger_property(property_uri):
                            populated_trigger_properties.append(property_uri)
                    else:
                        # No value found on the trigger source -- reset to
                        # the widget's default so leftover state from a
                        # prior selection doesn't masquerade as belonging
                        # to the new source.
                        self.logger.debug(f"  No value found for {property_uri}, resetting to default")
                        self._reset_widget_to_default(property_uri)

                    # make_read_only locks ALL populate-target fields
                    # whenever the source is selected -- even those the
                    # source has no value for.  Otherwise the user can
                    # type into a "missing" field and the value silently
                    # diverges from the source (strip-on-export drops it
                    # for batch-owned predicates; pre-strip code would
                    # have persisted ghost data).  Reconciling missing
                    # values means editing the source individual, not
                    # the dependent form.
                    if constraint.make_read_only:
                        self._set_widget_enabled(property_uri, False)
                    elif not value:
                        self._set_widget_enabled(property_uri, True)

                # Re-evaluate constraints for any populated trigger properties
                # This ensures visibility/other constraints respond to programmatically set values
                for trigger_prop in populated_trigger_properties:
                    self.logger.debug(f"Re-evaluating constraints for populated trigger: {trigger_prop}")
                    self._on_trigger_changed(trigger_prop)

        except Exception as e:
            self.logger.error(f"Population operation failed: {e}", exc_info=True)
            self._record_error(constraint.uri, str(e))

    def _query_nested_properties(self, individual_uri: str,
                                 populate_fields: list[tuple]) -> dict[str, Any]:
        """
        Query an individual's properties, following ``dyn:hasMaterial``.

        First reads the requested properties off *individual_uri*; any
        properties not found are then re-queried on the linked
        :class:`dyn:Material` (when a ``dyn:hasMaterial`` triple
        exists).  Used to surface material-side properties (wave speed,
        elastic modulus, etc.) when populating from a bar individual.

        Parameters
        ----------
        individual_uri : str
            URI of the individual being queried.
        populate_fields : list of tuple
            ``(property_uri, display_label)`` pairs from the
            constraint.

        Returns
        -------
        dict[str, Any]
            Property URI → value: literal / URI string, QV dict, or
            bounds dict (see
            :meth:`OntologyManager.get_individual_property_values`).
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
            # Check if this individual has a hasMaterial property.  The
            # query binds its URIs verbatim, so the prefixed form must be
            # resolved first: an unresolved 'dyn:hasMaterial' matched
            # nothing and left this whole follow dead.
            has_material = str(
                self.ontology_manager.namespace_manager.resolve_prefixed_uri(
                    'dyn:hasMaterial'
                )
            )
            material_uri_result = self.ontology_manager.get_individual_property_values(
                individual_uri,
                [has_material]
            )

            material_uri = material_uri_result.get(has_material)
            if material_uri:
                # Query material properties
                material_properties = self.ontology_manager.get_individual_property_values(
                    material_uri,
                    missing_properties
                )
                # Merge material properties into result
                property_values.update(material_properties)

                # Also add the material name/URI itself if requested
                if has_material in property_uris:
                    property_values[has_material] = material_uri

        return property_values

    def _is_trigger_property(self, property_uri: str) -> bool:
        """Return True if *property_uri* is a trigger for any constraint."""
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

    def _extract_widget_unit(self, property_uri: str) -> str | None:
        """Return the bound measurement widget's selected unit URI, or ``None``."""
        field = self.active_form.form_fields.get(property_uri)
        if field is None:
            return None
        return widget_values.extract_widget_unit(field.widget)

    def _set_widget_unit(self, property_uri: str, unit_uri: str) -> None:
        """Select *unit_uri* on the measurement widget bound to *property_uri*."""
        field = self.active_form.form_fields.get(property_uri)
        if field is not None:
            widget_values.set_widget_unit(field.widget, unit_uri)

    def _set_widget_decimals(self, property_uri: str, decimals: int) -> None:
        """Set the value-spinbox decimal count on the widget bound to *property_uri*."""
        field = self.active_form.form_fields.get(property_uri)
        if field is not None:
            widget_values.set_widget_decimals(field.widget, decimals)

    def _set_field_visibility(self, field_uri: str, visible: bool) -> None:
        """Toggle widget + label visibility for *field_uri*.

        Also runs the group-visibility sync so a ``QGroupBox`` whose
        only field is hidden by a constraint does not leave an empty
        titled container on the form.  See :meth:`_sync_group_visibility`.

        When the field's hidden state actually changes, the change
        cascades: a hidden trigger reads as unset
        (:meth:`_get_trigger_values`), so every rule the field triggers
        re-runs (bounded by ``MAX_RETRIGGER_DEPTH`` nested cascades),
        and a calculated field is marked for
        :meth:`_settle_calculations` (cleared while hidden, recomputed
        when shown).  A machined specimen's hidden build orientation
        therefore no longer keeps Build Angle shown.
        """
        field = self.active_form.form_fields.get(field_uri)
        if field is None:
            return
        was_hidden = is_rule_hidden(field.widget)
        widget_values.set_field_visibility(field, visible)
        self._sync_group_visibility(field.group_name)
        if is_rule_hidden(field.widget) == was_hidden:
            return
        if field_uri in self._calc_rules_by_target:
            self._touched_calc_targets.add(field_uri)
        if field_uri in self.constraints_by_trigger:
            self._cascade_visibility_change(field_uri)

    def _cascade_visibility_change(self, trigger_property: str) -> None:
        """Re-run the rules of a trigger whose visibility just changed."""
        if self._visibility_cascade_depth >= MAX_RETRIGGER_DEPTH:
            self.logger.warning(
                f"Visibility cascade deeper than {MAX_RETRIGGER_DEPTH} at "
                f"{trigger_property}; stopped"
            )
            return
        self._visibility_cascade_depth += 1
        self._evaluation_depth += 1
        try:
            self._run_rules_for(trigger_property)
        finally:
            self._evaluation_depth -= 1
            self._visibility_cascade_depth -= 1

    def _sync_group_visibility(self, group_name: str) -> None:
        """Hide the ``QGroupBox`` when every field in *group_name* is hidden.

        Without this, a group whose only field is a constraint-hidden
        property (e.g. ``hasModel`` / ``hasObservedPorosity`` on the
        SpecimenBatchID form) leaves an empty titled container with
        no rows — visible noise that suggests the user "should" fill
        something they cannot.

        Uses ``not isHidden()`` (explicitly-not-hidden) rather than
        ``isVisible()`` because ``isVisible()`` returns ``False`` for
        every widget while the form's top-level window hasn't been
        ``show()``'d yet (Qt visibility is a function of the whole
        ancestor chain). During the initial constraint pass — which
        runs right after the form is built but before the activity
        widget is shown — every widget's ``isVisible()`` is ``False``,
        so the old logic collapsed every group whose contents had any
        constraint-driven hides. ``isHidden()`` is local to the widget:
        ``True`` only when ``setVisible(False)`` was called on it
        directly, which is the actual signal we care about.
        """
        if not group_name or self.active_form is None:
            return

        group_fields = [
            f for f in self.active_form.form_fields.values()
            if f.group_name == group_name
        ]
        if not group_fields:
            return

        any_visible = any(not f.widget.isHidden() for f in group_fields)

        # Walk the Qt parent chain to find the QGroupBox container.
        from PyQt6.QtWidgets import QGroupBox

        box = group_fields[0].widget.parentWidget()
        while box is not None and not isinstance(box, QGroupBox):
            box = box.parentWidget()
        if box is not None:
            box.setVisible(any_visible)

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
                                      exclude_classes: list[str] | None = None,
                                      filter_by_classes: list[str] | None = None,
                                      is_required: bool = False) -> None:
        """
        Repopulate a combo box with class-filtered choices.

        Parameters
        ----------
        widget : QComboBox
            Combo box to repopulate.
        range_class : str
            Range class URI used to enumerate candidate individuals.
        exclude_classes : list of str or None, optional
            Class URIs whose instances should be excluded.
        filter_by_classes : list of str or None, optional
            When provided, only individuals matching at least one of
            these classes are kept.
        is_required : bool, optional
            When ``False``, prepends a ``"(Select...)"`` placeholder
            entry.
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

    def reload_constraints(self) -> None:
        """Reload constraints from TTL files and re-wire the active form."""
        self.constraint_manager.reload()
        if self.active_form and self.active_class_uri:
            self.setup_dependencies(self.active_form, self.active_class_uri)

    def get_statistics(self) -> dict[str, Any]:
        """
        Return the unified statistics dict for telemetry and tests.

        Follows the structure documented in ``tools/STATISTICS_SPEC.md``:

        - ``configuration`` — static setup (calculations available,
          constraint manager status)
        - ``execution`` — runtime counters (evaluations, operation
          executions, trigger fires)
        - ``health`` — current active state (form bound, active
          triggers, ``trigger_bindings`` count)
        - ``errors`` — bounded recent-errors buffer
        - ``components`` — nested :class:`ConstraintManager` statistics

        Returns
        -------
        dict[str, Any]
            JSON-serialisable statistics snapshot.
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
                    # `trigger_bindings`: total constraint↔trigger edges across the
                    # active form (was `connected_signals` until the Qt-signal
                    # teardown — see commit `da52d68`).
                    'trigger_bindings': sum(len(constraints) for constraints in self.constraints_by_trigger.values())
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
