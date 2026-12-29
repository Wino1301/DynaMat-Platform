"""
Load and parse UI constraint definitions from constraint TTL files.

Role
----
Reads ``gui_constraint_vocabulary.ttl`` plus every ``gui_*_rules.ttl``
under :attr:`Config.ONTOLOGY_DIR`/constraints, parses each
``gui:Constraint`` instance into a :class:`Constraint` dataclass, and
exposes structured per-class lookup for :class:`DependencyManager`.
The graph is local to this manager so the constraint vocabulary's
``gui:`` prefix does not collide with the platform-wide one.

Ontology Terms
--------------
- ``gui:Constraint`` — root class for every parsed constraint.
- ``gui:forClass`` — domain class the constraint applies to.
- ``gui:triggers`` / ``gui:triggerLogic`` / ``gui:whenValue`` — trigger
  pattern.
- ``gui:showFields`` / ``gui:hideFields`` — visibility ops.
- ``gui:calculationFunction`` / ``gui:calculationTarget`` /
  ``gui:calculationInputs`` — calculation op.
- ``gui:generationTemplate`` / ``gui:generationTarget`` /
  ``gui:generationInputs`` — generation op.
- ``gui:populateFields`` / ``gui:makeReadOnly`` / ``gui:targetWidget``
  — population op.
- ``gui:applyToFields`` / ``gui:excludeClass`` / ``gui:filterByClass``
  — filtering op.
- ``gui:priority`` — execution order (descending).

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.dependency_manager` and
  :mod:`dynamat.ontology.rules.rule_evaluator` — the two consumers of
  :meth:`ConstraintManager.get_constraints_for_class` (the Qt form and
  the record-level executor behind the save gate).
- :mod:`dynamat.ontology.core` — :class:`NamespaceManager` for
  trigger-logic local-name extraction.
- :mod:`dynamat.config` — supplies ``Config.ONTOLOGY_DIR`` for the
  default constraint directory.

Notes
-----
The constraint vocabulary shares the platform-wide ``gui:`` prefix
(``https://dynamat.utep.edu/ontology/gui#``) registered in
:class:`NamespaceManager`.  Constraint terms (``gui:Constraint``,
``gui:triggers``, ``gui:showFields``, …) coexist with form-annotation
terms (``gui:hasFormGroup``, ``gui:hasDisplayName``, …) under one
canonical namespace — there is no name overlap between the two.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF, RDFS, XSD
from rdflib.term import Node

from dynamat.config import Config
from dynamat.ontology import NamespaceManager

logger = logging.getLogger(__name__)


class TriggerLogic(Enum):
    """Logic gate for combining multiple trigger conditions.

    ``ANY`` matches when any trigger matches its expected value;
    ``ALL`` requires every trigger to match; ``XOR`` requires exactly
    one match.
    """

    ANY = "ANY"
    ALL = "ALL"
    XOR = "XOR"


@dataclass
class Constraint:
    """
    Unified UI constraint carrying any combination of operations.

    A single constraint can declare visibility (show/hide fields),
    calculation (compute a derived value), generation (build an ID
    from a template), population (copy fields from a selected
    individual), and filtering (constrain a dropdown's choices by
    class membership).  Every operation defined on the same constraint
    runs atomically when the trigger condition is met.

    Parameters
    ----------
    uri : str
        Constraint URI (e.g. ``'gui:specimen_c001'``).
    label : str
        ``rdfs:label`` text used in logs and statistics.
    comment : str
        ``rdfs:comment`` text describing the constraint's purpose.
    for_class : str
        Domain class URI from ``gui:forClass``.
    triggers : list[str]
        Property URIs whose value changes re-evaluate this constraint.
    trigger_logic : TriggerLogic or None
        Gate for multi-trigger / multi-when_value combinations; the
        condition evaluator picks a sensible default per pattern when
        ``None``.
    when_values : list[str]
        Expected trigger values; matched against current trigger
        widget values.
    priority : int
        Execution order (descending — high priority runs first; lower
        priorities run last and can override).

    Attributes
    ----------
    show_fields, hide_fields : list[str] or None
        Visibility-op targets.
    calculation_function, calculation_target : str or None
        Calculation function name (resolved by
        :class:`CalculationEngine`) and target property URI.
    calculation_inputs : list[str | tuple[str, ...]] or None
        Mixed list of flat property URIs and nested tuples.  Each
        nested tuple is ``(form_field_uri, *intermediate_prop_uris,
        param_name_str)`` with length ≥ 3.
    target_records_input : bool
        ``gui:targetRecordsInput``: the target is the record's own copy
        of the rule's single nested input, which the check of a stored
        record reads instead of the catalog
        (:meth:`RuleEvaluator.evaluate`, *recorded_inputs*).
    generation_template, generation_target : str or None
        Template string and target property URI.
    generation_inputs : list[str] or None
        Trigger property URIs forwarded as template inputs.
    populate_fields : list[tuple[str, str]] or None
        ``(source_property_uri, display_label)`` pairs.
    make_read_only : bool
        When ``True``, populated fields are also disabled.
    target_widget : str or None
        Custom widget identifier (e.g. ``"BarMaterialProperties"``);
        when set, population renders into a
        :class:`PropertyDisplayWidget` instead of regular fields.
    apply_to_fields : list[str] or None
        Filter target — fields whose dropdown contents should be
        filtered.
    exclude_classes : list[str] or None
        Filter criterion — class URIs whose instances are removed
        from candidate dropdowns.
    filter_by_classes : list[str] or None
        Filter criterion — when set, only individuals matching at
        least one of these class URIs are kept.
    """

    uri: str
    label: str
    comment: str
    for_class: str
    triggers: list[str]
    trigger_logic: TriggerLogic | None
    when_values: list[str]
    priority: int

    # Visibility operations
    show_fields: list[str] | None = None
    hide_fields: list[str] | None = None

    # Calculation operation
    calculation_function: str | None = None
    calculation_target: str | None = None
    calculation_inputs: list[str | tuple[str, ...]] | None = None
    target_records_input: bool = False

    # Generation operation
    generation_template: str | None = None
    generation_target: str | None = None
    generation_inputs: list[str] | None = None

    # Population operation
    populate_fields: list[tuple[str, str]] | None = None
    make_read_only: bool = False
    target_widget: str | None = None

    # Filtering operations
    # `apply_to_fields` is the *target* (which dropdowns to filter).
    apply_to_fields: list[str] | None = None
    # `exclude_classes` and `filter_by_classes` are the *criteria* —
    # `has_filter_op` returns True only when at least one criterion is
    # set, because an apply_to_fields-only constraint would be a no-op.
    exclude_classes: list[str] | None = None
    filter_by_classes: list[str] | None = None

    def has_visibility_ops(self) -> bool:
        """Return True when at least one of ``show_fields`` / ``hide_fields`` is set."""
        return bool(self.show_fields or self.hide_fields)

    def has_calculation_op(self) -> bool:
        """Return True when both calculation function and target are set."""
        return bool(self.calculation_function and self.calculation_target)

    def has_generation_op(self) -> bool:
        """Return True when both generation template and target are set."""
        return bool(self.generation_template and self.generation_target)

    def has_population_op(self) -> bool:
        """Return True when ``populate_fields`` is non-empty."""
        return bool(self.populate_fields)

    def has_filter_op(self) -> bool:
        """Return True when at least one filter *criterion* is set.

        ``apply_to_fields`` is the filter target and is intentionally
        excluded — a constraint with only targets but no criteria is
        a no-op and never fires.
        """
        return bool(self.filter_by_classes or self.exclude_classes)


class ConstraintManager:
    """
    Load and cache constraint definitions from TTL files.

    Reads the constraint vocabulary plus every rule file under
    *constraint_dir*, parses each ``gui:Constraint`` instance into a
    :class:`Constraint`, and indexes them by URI and by domain class.
    The internal :class:`rdflib.Graph` is private to this manager so
    the constraint vocabulary's ``gui:`` prefix never collides with
    the platform-wide one.

    Parameters
    ----------
    constraint_dir : pathlib.Path or None, optional
        Directory containing constraint TTL files.  Defaults to
        ``Config.ONTOLOGY_DIR / "constraints"`` when ``None``.

    Attributes
    ----------
    constraint_dir : pathlib.Path
        Resolved constraint directory.
    graph : rdflib.Graph
        Local in-memory graph holding the constraint vocabulary +
        rules.
    GUI : rdflib.Namespace
        Platform-wide ``gui:`` namespace
        (``https://dynamat.utep.edu/ontology/gui#``); shared with
        form-annotation terms.
    DYN : rdflib.Namespace
        Domain namespace (``https://dynamat.utep.edu/ontology#``).
    constraints_by_class : dict[str, list[Constraint]]
        Class URI → list of constraints declared on that class.
    constraints_by_uri : dict[str, Constraint]
        Constraint URI → :class:`Constraint`.
    """

    # Platform-wide gui: namespace — same binding as NamespaceManager.GUI.
    # Constraint terms (Constraint, triggers, showFields, …) coexist with
    # form-annotation terms (hasFormGroup, hasDisplayName, …) under this
    # one canonical namespace — there is no name overlap.
    GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")
    DYN = Namespace("https://dynamat.utep.edu/ontology#")

    def __init__(self, constraint_dir: Path | None = None):
        self.logger = logging.getLogger(__name__)
        self.constraint_dir = constraint_dir or (Config.ONTOLOGY_DIR / "constraints")

        # Initialize RDF graph + namespace bindings
        self.graph = Graph()
        self._bind_namespaces()

        # Constraint cache
        self.constraints_by_class: dict[str, list[Constraint]] = {}
        self.constraints_by_uri: dict[str, Constraint] = {}

        # Load constraints
        self._load_constraints()

        self.logger.info(
            f"ConstraintManager initialized: {len(self.constraints_by_uri)} constraints "
            f"loaded for {len(self.constraints_by_class)} classes"
        )

    def _bind_namespaces(self) -> None:
        """Bind ``gui:`` and ``dyn:`` prefixes on the local graph."""
        self.graph.bind("gui", self.GUI)
        self.graph.bind("dyn", self.DYN)

    def _load_constraints(self) -> None:
        """Load vocabulary + all ``gui_*_rules.ttl`` files, then parse."""
        if not self.constraint_dir.exists():
            self.logger.warning(f"Constraint directory not found: {self.constraint_dir}")
            return

        # Load vocabulary first
        vocab_file = self.constraint_dir / "gui_constraint_vocabulary.ttl"
        if vocab_file.exists():
            try:
                self.graph.parse(vocab_file, format="turtle")
                self.logger.info(f"Loaded vocabulary from {vocab_file}")
            except Exception as e:
                self.logger.error(f"Failed to load vocabulary: {e}")

        # Load all rule files
        for rule_file in self.constraint_dir.glob("gui_*_rules.ttl"):
            try:
                self.graph.parse(rule_file, format="turtle")
                self.logger.info(f"Loaded rules from {rule_file}")
            except Exception as e:
                self.logger.error(f"Failed to load rules from {rule_file}: {e}")

        # Parse constraints from graph
        self._parse_constraints()

    def _parse_constraints(self) -> None:
        """Walk every ``gui:Constraint`` instance and parse it into the caches."""
        constraint_query = """
        SELECT DISTINCT ?constraint
        WHERE {
            ?constraint a gui:Constraint .
        }
        """
        for row in self.graph.query(constraint_query):
            try:
                constraint_uri = str(row.constraint)
                constraint = self._parse_single_constraint(constraint_uri)
            except Exception as e:
                self.logger.error(
                    f"Failed to parse constraint {row.constraint}: {e}", exc_info=True
                )
                continue

            if constraint is None:
                continue

            self.constraints_by_uri[constraint.uri] = constraint
            self.constraints_by_class.setdefault(constraint.for_class, []).append(constraint)

    def _parse_single_constraint(self, constraint_uri: str) -> Constraint | None:
        """
        Parse one constraint URI into a :class:`Constraint`.

        Parameters
        ----------
        constraint_uri : str
            URI of the constraint to parse.

        Returns
        -------
        Constraint or None
            Parsed constraint, or ``None`` on parse failure (the error
            is logged with traceback).
        """
        constraint_ref = URIRef(constraint_uri)

        try:
            # Core properties
            label = str(self.graph.value(constraint_ref, RDFS.label) or "")
            comment = str(self.graph.value(constraint_ref, RDFS.comment) or "")
            for_class = str(self.graph.value(constraint_ref, self.GUI.forClass) or "")
            trigger_logic_uri = self.graph.value(constraint_ref, self.GUI.triggerLogic)
            priority_val = self.graph.value(constraint_ref, self.GUI.priority)

            trigger_logic = (
                TriggerLogic(NamespaceManager.extract_local_name(str(trigger_logic_uri)))
                if trigger_logic_uri else None
            )
            # `is not None` (not truthy) so a deliberate gui:priority 0 is preserved.
            priority = int(priority_val) if priority_val is not None else 999

            triggers = self._get_all_values(constraint_ref, self.GUI.triggers)
            when_values = self._get_all_values(constraint_ref, self.GUI.whenValue)

            # Visibility operations
            show_fields = self._get_all_values(constraint_ref, self.GUI.showFields)
            hide_fields = self._get_all_values(constraint_ref, self.GUI.hideFields)

            # Calculation operation
            calc_func_uri = self.graph.value(constraint_ref, self.GUI.calculationFunction)
            calc_target_uri = self.graph.value(constraint_ref, self.GUI.calculationTarget)
            calc_inputs = self._get_calculation_inputs(constraint_ref)

            calculation_function = str(calc_func_uri) if calc_func_uri else None
            calculation_target = str(calc_target_uri) if calc_target_uri else None
            target_records_input = self._get_boolean(constraint_ref, self.GUI.targetRecordsInput)
            if target_records_input and not (
                calculation_target and len(calc_inputs) == 1 and isinstance(calc_inputs[0], tuple)
            ):
                self.logger.warning(
                    f"gui:targetRecordsInput on {constraint_uri} needs a calculation target "
                    f"and exactly one nested input. Ignored."
                )
                target_records_input = False

            # Generation operation
            gen_template_uri = self.graph.value(constraint_ref, self.GUI.generationTemplate)
            gen_target_uri = self.graph.value(constraint_ref, self.GUI.generationTarget)
            gen_inputs = self._get_all_values(constraint_ref, self.GUI.generationInputs)

            generation_template = str(gen_template_uri) if gen_template_uri else None
            generation_target = str(gen_target_uri) if gen_target_uri else None

            # Population operation
            populate_fields_raw = self._get_populate_fields(constraint_ref)
            make_read_only = self._get_boolean(constraint_ref, self.GUI.makeReadOnly)
            target_widget_val = self.graph.value(constraint_ref, self.GUI.targetWidget)
            target_widget = str(target_widget_val) if target_widget_val else None

            # Filtering operations
            apply_to_fields = self._get_all_values(constraint_ref, self.GUI.applyToFields)
            exclude_classes = self._get_all_values(constraint_ref, self.GUI.excludeClass)
            filter_by_classes = self._get_all_values(constraint_ref, self.GUI.filterByClass)

            constraint = Constraint(
                uri=constraint_uri,
                label=label,
                comment=comment,
                for_class=for_class,
                triggers=triggers,
                trigger_logic=trigger_logic,
                when_values=when_values,
                priority=priority,
                show_fields=show_fields or None,
                hide_fields=hide_fields or None,
                calculation_function=calculation_function,
                calculation_target=calculation_target,
                calculation_inputs=calc_inputs or None,
                target_records_input=target_records_input,
                generation_template=generation_template,
                generation_target=generation_target,
                generation_inputs=gen_inputs or None,
                populate_fields=populate_fields_raw or None,
                make_read_only=make_read_only,
                target_widget=target_widget,
                apply_to_fields=apply_to_fields or None,
                exclude_classes=exclude_classes or None,
                filter_by_classes=filter_by_classes or None,
            )

            ops = []
            if constraint.has_visibility_ops():
                ops.append("visibility")
            if constraint.has_calculation_op():
                ops.append("calculation")
            if constraint.has_generation_op():
                ops.append("generation")
            if constraint.has_population_op():
                ops.append("population")
            if constraint.has_filter_op():
                ops.append("filtering")
            self.logger.debug(
                f"Parsed constraint {constraint.label}: "
                f"triggers={len(triggers)}, operations=[{', '.join(ops)}]"
            )
            return constraint

        except Exception as e:
            self.logger.error(f"Error parsing constraint {constraint_uri}: {e}", exc_info=True)
            return None

    # ------------------------------------------------------------------
    # RDF list parsing primitives (shared by the three parsers below)
    # ------------------------------------------------------------------

    def _is_rdf_list(self, obj) -> bool:
        """Return True if *obj* is the head of an RDF list in the graph."""
        return (obj, RDF.first, None) in self.graph

    def _walk_list(self, list_obj) -> Iterator[Node]:
        """Yield items from an :class:`rdflib.collection.Collection`.

        Errors are logged and the iterator stops; the caller decides
        how to handle a partial list.
        """
        try:
            yield from Collection(self.graph, list_obj)
        except Exception as e:
            self.logger.error(f"Failed to parse RDF list: {e}")

    def _get_boolean(self, subject: URIRef, predicate: URIRef) -> bool:
        """
        Return an ``xsd:boolean`` value of *predicate*; ``False`` when absent.

        Only an ``xsd:boolean`` literal is trusted: a plain
        ``Literal("false")`` (no datatype) is truthy under ``bool()``,
        which would silently misread.  Any other shape is malformed TTL,
        logged and read as ``False``.
        """
        value = self.graph.value(subject, predicate)
        if value is None:
            return False
        if isinstance(value, Literal) and value.datatype == XSD.boolean:
            return bool(value.toPython())
        self.logger.warning(
            f"gui:{NamespaceManager.extract_local_name(str(predicate))} on {subject} expected "
            f"xsd:boolean, got {type(value).__name__}: {value!r}. Defaulting to False."
        )
        return False

    def _get_all_values(self, subject: URIRef, predicate: URIRef) -> list[str]:
        """
        Return every value of *predicate* on *subject* as strings.

        Handles both repeated triples and RDF lists transparently —
        list items are flattened into the result. Empty TTL lists
        (``()``) parse as ``rdf:nil``; those are filtered out so a
        constraint declared with ``gui:showFields ()`` produces an
        empty Python list rather than ``['…#nil']`` (which would later
        be mistaken for a real field URI and would also flip
        :meth:`DependencyManager._should_apply_inverse` into the
        "complete" branch, suppressing the inverse that should fire
        when the condition isn't met).
        """
        nil_str = str(RDF.nil)
        values: list[str] = []
        for obj in self.graph.objects(subject, predicate):
            if self._is_rdf_list(obj):
                values.extend(str(item) for item in self._walk_list(obj))
            else:
                values.append(str(obj))
        return [v for v in values if v != nil_str]

    def _get_populate_fields(self, subject: URIRef) -> list[tuple[str, str]]:
        """
        Parse ``gui:populateFields`` into ``(uri, label)`` tuples.

        Expected TTL shape::

            gui:populateFields (
                (dyn:hasPhase1Material "Phase 1 Material")
                (dyn:hasPhase2Material "Phase 2 Material")
            ) ;

        Inner lists must have at least 2 elements (URI + label).
        Shorter inner lists are dropped at parse time with a warning
        — the explicit label is required, which surfaces authoring
        mistakes loudly instead of rendering raw URIs as field
        labels at runtime.

        Parameters
        ----------
        subject : rdflib.URIRef
            Constraint URI being parsed.

        Returns
        -------
        list[tuple[str, str]]
            ``(source_property_uri, display_label)`` pairs.
        """
        populate_list_obj = self.graph.value(subject, self.GUI.populateFields)
        if not populate_list_obj:
            return []

        populate_fields: list[tuple[str, str]] = []
        for item in self._walk_list(populate_list_obj):
            if not self._is_rdf_list(item):
                continue
            inner_items = list(self._walk_list(item))
            if len(inner_items) >= 2:
                populate_fields.append((str(inner_items[0]), str(inner_items[1])))
            else:
                self.logger.warning(
                    f"Dropping populate_fields entry on {subject} — "
                    f"need (uri label) pair, got {len(inner_items)} element(s): "
                    f"{inner_items}"
                )
        return populate_fields

    def _get_calculation_inputs(self, subject: URIRef) -> list[str | tuple[str, ...]]:
        """
        Parse ``gui:calculationInputs`` into mixed flat + nested entries.

        Two shapes per element are supported:

        - **Flat URI** — a single property reference, e.g.
          ``dyn:hasStrikerVelocity``, parsed as the URI string.
        - **Nested tuple** — an inner RDF list of length ≥ 3 holding
          ``(form_field_uri, *intermediate_prop_uris, param_name_str)``.
          ``DependencyManager._resolve_nested_input`` requires this
          minimum length; nested lists shorter than 3 are dropped at
          parse time with a warning so malformed TTL surfaces loudly
          instead of silently failing at consumption.

        Parameters
        ----------
        subject : rdflib.URIRef
            Constraint URI being parsed.

        Returns
        -------
        list[str | tuple[str, ...]]
            Mixed list of URI strings and tuples of strings.
        """
        calc_inputs_obj = self.graph.value(subject, self.GUI.calculationInputs)
        if not calc_inputs_obj:
            return []

        inputs: list[str | tuple[str, ...]] = []
        for item in self._walk_list(calc_inputs_obj):
            if self._is_rdf_list(item):
                # Last element is a Literal param name; preceding are URIs (path).
                # Consumer requires len ≥ 3 (form_field, ≥1 intermediate prop,
                # param name); reject shorter shapes at load time.
                path_elements = tuple(str(el) for el in self._walk_list(item))
                if len(path_elements) >= 3:
                    inputs.append(path_elements)
                    self.logger.debug(f"Parsed nested calculation input: {path_elements}")
                else:
                    self.logger.warning(
                        f"Dropping nested calculation input on {subject} — "
                        f"need ≥ 3 elements (form_field, intermediate_prop(s), "
                        f"param_name), got {len(path_elements)}: {path_elements}"
                    )
            else:
                inputs.append(str(item))
                self.logger.debug(f"Parsed flat calculation input: {item}")
        return inputs

    # ============================================================================
    # PUBLIC API
    # ============================================================================

    def get_constraints_for_class(self, class_uri: str) -> list[Constraint]:
        """
        Return every constraint declared on *class_uri*, sorted by priority.

        Higher priority values run first; lower priority values run
        last and may override earlier results (e.g. shape-specific
        visibility rules at low priority override defaults).

        Parameters
        ----------
        class_uri : str
            Class URI (e.g. ``'dyn:Specimen'``).

        Returns
        -------
        list[Constraint]
            Constraints sorted by priority descending.
        """
        constraints = self.constraints_by_class.get(class_uri, [])
        return sorted(constraints, key=lambda c: c.priority, reverse=True)

    def get_constraint(self, constraint_uri: str) -> Constraint | None:
        """
        Look up a single constraint by URI.

        Parameters
        ----------
        constraint_uri : str
            Constraint URI.

        Returns
        -------
        Constraint or None
            The constraint, or ``None`` when no constraint with that
            URI is loaded.
        """
        return self.constraints_by_uri.get(constraint_uri)

    def reload(self) -> None:
        """Discard the cache and re-parse every TTL file."""
        self.graph = Graph()
        self._bind_namespaces()
        self.constraints_by_class.clear()
        self.constraints_by_uri.clear()
        self._load_constraints()
        self.logger.info("Constraints reloaded")

    def get_statistics(self) -> dict[str, Any]:
        """
        Return the unified statistics dict for telemetry and tests.

        Structure follows ``tools/STATISTICS_SPEC.md``:

        - ``configuration`` — static setup (directory + counts).
        - ``execution`` — runtime counters (placeholder until lookups
          are tracked).
        - ``health`` — load state (graph populated, directory
          present).
        - ``content`` — domain-specific characteristics (operation
          mix, priority distribution, trigger complexity, logic-gate
          usage).

        Returns
        -------
        dict[str, Any]
            JSON-serialisable statistics snapshot.
        """
        operation_counts = {
            'visibility': 0,
            'calculation': 0,
            'generation': 0,
            'population': 0,
            'filtering': 0,
            'multi_operation': 0
        }
        priority_dist = {
            'low (1-100)': 0,
            'medium (101-500)': 0,
            'high (501+)': 0
        }
        trigger_complexity = {
            'single_trigger': 0,
            'multi_trigger': 0
        }
        trigger_logic_usage = {
            'ANY': 0,
            'ALL': 0,
            'XOR': 0,
            'None': 0
        }

        for constraint in self.constraints_by_uri.values():
            ops_count = 0
            if constraint.has_visibility_ops():
                operation_counts['visibility'] += 1
                ops_count += 1
            if constraint.has_calculation_op():
                operation_counts['calculation'] += 1
                ops_count += 1
            if constraint.has_generation_op():
                operation_counts['generation'] += 1
                ops_count += 1
            if constraint.has_population_op():
                operation_counts['population'] += 1
                ops_count += 1
            if constraint.has_filter_op():
                operation_counts['filtering'] += 1
                ops_count += 1
            if ops_count > 1:
                operation_counts['multi_operation'] += 1

            if constraint.priority <= 100:
                priority_dist['low (1-100)'] += 1
            elif constraint.priority <= 500:
                priority_dist['medium (101-500)'] += 1
            else:
                priority_dist['high (501+)'] += 1

            if len(constraint.triggers) == 1:
                trigger_complexity['single_trigger'] += 1
            else:
                trigger_complexity['multi_trigger'] += 1

            if constraint.trigger_logic == TriggerLogic.ANY:
                trigger_logic_usage['ANY'] += 1
            elif constraint.trigger_logic == TriggerLogic.ALL:
                trigger_logic_usage['ALL'] += 1
            elif constraint.trigger_logic == TriggerLogic.XOR:
                trigger_logic_usage['XOR'] += 1
            else:
                trigger_logic_usage['None'] += 1

        total_triggers = sum(len(c.triggers) for c in self.constraints_by_uri.values())
        avg_triggers = total_triggers / len(self.constraints_by_uri) if self.constraints_by_uri else 0

        return {
            'configuration': {
                'constraint_directory': str(self.constraint_dir),
                'total_constraints': len(self.constraints_by_uri),
                'classes_with_constraints': len(self.constraints_by_class)
            },
            'execution': {
                'total_lookups': 0  # Future: track constraint lookups
            },
            'health': {
                'constraint_dir_exists': self.constraint_dir.exists(),
                'graph_populated': len(self.graph) > 0,
                'graph_triple_count': len(self.graph),
            },
            'content': {
                'operations': operation_counts,
                'priority_distribution': priority_dist,
                'trigger_complexity': {
                    **trigger_complexity,
                    'average_triggers_per_constraint': round(avg_triggers, 2)
                },
                'trigger_logic_usage': trigger_logic_usage
            }
        }
