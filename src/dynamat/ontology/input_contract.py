"""Cross-file SHACL validation engine: merge-and-scope over a data graph.

Role
----
The ontology layer's cross-file SHACL engine. Wraps ``pyshacl.validate``
behind a small façade that validates a data graph assembled from many
files (or one in-memory export) against the loaded ontology's shapes,
with three choices that make the result both correct and fast:

- **Selective subclass closure** instead of pyshacl's RDFS inference,
  so ``sh:class`` sees subclass instances without ``rdfs:domain``
  inference falsely multi-typing them (``inference='none'``).
- **Scoping to the data** (``scope_to_data`` / ``scope_subjects``), so
  pre-existing catalog issues never surface as the caller's violations.
- **Type-only augmentation** (:func:`augment_with_external_types`), so
  ``sh:class`` on a reference to a catalog individual resolves without
  merging the whole ontology into the validation target.

Two generated checks run in the same pass, so every gate enforces them:

- **Storage units.**  pyshacl's shapes graph is the ontology plus one
  shape per measurement property, generated from its ``dyn:hasUnit``
  (the canonical storage unit) and ``qudt:hasQuantityKind``
  (:mod:`dynamat.ontology.generated_shapes`).
- **Form rules.**  A contract built with :meth:`from_ontology_manager`
  carries a Qt-free
  :class:`~dynamat.ontology.rules.rule_evaluator.RuleEvaluator` and,
  after pyshacl, compares every in-scope record with what the ``gui:``
  rules produce (:mod:`dynamat.ontology.rule_conformance`); differences
  join the report as violations whose source shape is the rule.

The structured :class:`ValidationReport` maps SHACL ``sh:severity``
levels onto caller behaviour: violations block, warnings prompt, infos
pass through silently.

Three consumers, all on the pre-augmented fast path
(:func:`augment_with_external_types` + ``merge_ontology=False``): the
GUI form save gate (:func:`dynamat.gui.parsers.rdf_core.validate_graph`,
behind every ``gui/parsers`` writer), the analysis wizards' write-time
export gates (the third tier of the three-tier validation cadence,
after widget-level checks and slot-dependency checks), and the
``dynamat --validate`` data-tree pass in
:mod:`dynamat.ontology.tree_validation`. Because they share one engine,
a shape targeting an ancestor class (e.g. ``dyn:EntityShape`` on
``dyn:Entity``) reaches every descendant at every gate. The module imports only
rdflib (pyshacl lazily), so it carries no Qt dependency; it moved here
from ``dynamat.gui.widgets.analysis.shared`` so the ontology layer can
use it without importing the GUI, and that package still re-exports
the public names for wizard code.

Ontology Terms
--------------
- ``dyn:SHPBCompressionShape`` — example pathway shape consumed by the gate
- ``dyn:ReflectedDetectionRequiredConstraint`` — example conditional
  business rule fired by the gate for non-elastic SHPB tests
- ``dyn:replacesShape`` — a stage shape (``dyn:SHPBCompressionSetupShape``)
  a writer activates with ``validate_graph(stage_shapes=...)`` in place of
  the shapes it names
- ``sh:Violation``, ``sh:Warning``, ``sh:Info`` — severity terms that
  drive :class:`ValidationReport` slicing
- ``dyn:hasUnit`` / ``qudt:hasQuantityKind`` — the T-Box annotations the
  generated storage-unit shapes come from
- ``gui:Constraint`` — the form rules the rule-conformance check runs

Related Modules
---------------
- :mod:`dynamat.ontology.generated_shapes` — storage-unit shapes merged
  into the shapes graph
- :mod:`dynamat.ontology.record_stages` — the stage-shape variant of the
  shapes graph (imported lazily, only for a stage write)
- :mod:`dynamat.ontology.rule_conformance` — the form-rule check, run
  when a :class:`RuleEvaluator` is attached (imported lazily: it loads
  the :mod:`dynamat.ontology.rules` engines)
- :mod:`dynamat.ontology.manager` — supplies the loaded ontology graph
  (shapes, class definitions, catalog individuals)
- :mod:`dynamat.ontology.tree_validation` — data-tree consumer behind
  ``dynamat --validate``
- :mod:`dynamat.ontology.validation` — :class:`ValidationResult`, the
  severity-bucketed shape :meth:`ValidationReport.to_validation_result`
  converts to, and :class:`SHACLValidator`, the older single-graph
  validator (``inference='rdfs'``, one-hop subclass visibility) that
  no save gate uses any more
- :mod:`dynamat.gui.parsers.rdf_core` — ``validate_graph``, the GUI
  form save gate, routes through :func:`get_cached_contract`
- :mod:`dynamat.gui.widgets.analysis.shared` — re-exports the public
  names for the wizards; its ``analysis_state`` supplies the
  serialised graph the save gate validates

Public API
----------
- :class:`InputContract`
- :class:`ValidationReport`
- :class:`ValidationViolation`
- :func:`get_cached_contract`
- :func:`augment_with_external_types`
- :func:`record_subjects`
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS, Namespace

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager
    from dynamat.ontology.rules.rule_evaluator import RuleEvaluator
    from dynamat.ontology.validation import ValidationResult

SH = Namespace("http://www.w3.org/ns/shacl#")


def _format_rule_text(violations: list["ValidationViolation"]) -> str:
    """Plain-text block appended to the pyshacl report for rule results."""
    lines = ["", f"Form-rule conformance: {len(violations)} finding(s)"]
    for v in violations:
        path = f" ({v.path})" if v.path else ""
        lines.append(f"  [{v.severity}] {v.focus_node}{path}: {v.message}")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------
# Report types
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ValidationViolation:
    """
    One SHACL validation result, normalised for wizard consumption.

    Parameters
    ----------
    severity : str
        Local name of the SHACL severity term — one of ``"Violation"``,
        ``"Warning"``, or ``"Info"``. Maps directly onto the wizard's
        save-gate behaviour.
    focus_node : str
        URI (or BNode label) of the node the violation applies to.
    path : str or None
        Property path that triggered the violation, if any. Absent for
        node-level violations (e.g. failing ``sh:targetClass`` checks).
    message : str
        Human-readable message taken from the shape's ``sh:message`` or
        synthesised by pyshacl.
    source_shape : str or None
        URI of the ``sh:NodeShape`` that produced the violation, when
        available. Useful for linking back to the shape definition in
        diagnostics.
    value : str or None
        The offending value (``sh:value``) as a string, when pyshacl
        reports one. Carried through to
        :attr:`ValidationIssue.value` by
        :meth:`ValidationReport.to_validation_result` so the results
        dialog can show ``(value: ...)``.
    """

    severity: str
    focus_node: str
    path: str | None
    message: str
    source_shape: str | None = None
    value: str | None = None


@dataclass
class ValidationReport:
    """
    Structured outcome of a SHACL validation pass.

    ``conforms`` reflects pyshacl's overall verdict: ``True`` only when
    no violations of any severity (taking ``allow_warnings`` into
    account at validation time) were raised. The ``errors`` /
    ``warnings`` / ``infos`` accessors slice the flat ``violations``
    list by severity for direct wizard dispatch.

    Attributes
    ----------
    conforms : bool
        Overall pass/fail verdict over the in-scope results (SHACL and
        form rules).
    violations : list of ValidationViolation
        All raised results, regardless of severity: pyshacl's in the
        order it reported them, then the form-rule check's.
    raw_text : str
        The pyshacl human-readable report text, followed by a
        "Form-rule conformance" block when that check found anything.
        Useful for logs and
        for the validation results dialog when the structured form is
        insufficient.
    """

    conforms: bool
    violations: list[ValidationViolation] = field(default_factory=list)
    raw_text: str = ""

    @property
    def errors(self) -> list[ValidationViolation]:
        """Subset of ``violations`` with ``severity == "Violation"``."""
        return [v for v in self.violations if v.severity == "Violation"]

    @property
    def warnings(self) -> list[ValidationViolation]:
        """Subset of ``violations`` with ``severity == "Warning"``."""
        return [v for v in self.violations if v.severity == "Warning"]

    @property
    def infos(self) -> list[ValidationViolation]:
        """Subset of ``violations`` with ``severity == "Info"``."""
        return [v for v in self.violations if v.severity == "Info"]

    def __bool__(self) -> bool:
        """``True`` iff the report conforms; sugar for ``if report:``."""
        return self.conforms

    def to_validation_result(self) -> "ValidationResult":
        """
        Convert to the severity-bucketed :class:`ValidationResult` shape.

        The GUI form save gate (:func:`dynamat.gui.parsers.rdf_core.validate_graph`)
        and :class:`~dynamat.gui.widgets.validation_results_dialog.ValidationResultsDialog`
        consume :class:`~dynamat.ontology.validation.ValidationResult`,
        whose ``violations`` list holds blocking issues only and whose
        warnings / infos live in their own lists. This report keeps
        every severity in one flat list, so the conversion re-buckets
        by severity and carries focus node, path, value and source
        shape across unchanged.

        Returns
        -------
        ValidationResult
            ``conforms`` copied from this report; ``raw_report`` set to
            :attr:`raw_text`. An empty ``focus_node`` string maps to
            ``None``.

        Notes
        -----
        Imports :mod:`dynamat.ontology.validation` lazily: that module
        imports ``pyshacl`` at load time, which this module avoids.
        """
        from dynamat.ontology.validation import (  # lazy: pyshacl import cost
            ValidationIssue,
            ValidationResult,
            ValidationSeverity,
        )

        def _as_issue(v: ValidationViolation, severity: ValidationSeverity) -> ValidationIssue:
            return ValidationIssue(
                severity=severity,
                message=v.message,
                focus_node=v.focus_node or None,
                result_path=v.path,
                value=v.value,
                source_shape=v.source_shape,
            )

        return ValidationResult(
            conforms=self.conforms,
            violations=[_as_issue(v, ValidationSeverity.VIOLATION) for v in self.errors],
            warnings=[_as_issue(v, ValidationSeverity.WARNING) for v in self.warnings],
            infos=[_as_issue(v, ValidationSeverity.INFO) for v in self.infos],
            raw_report=self.raw_text,
        )


# ----------------------------------------------------------------------
# Augmentation helper
# ----------------------------------------------------------------------


def augment_with_external_types(
    data_graph: Graph,
    ontology_graph: Graph,
) -> Graph:
    """Inject minimal ``rdf:type`` stubs for catalog URIs referenced from ``data_graph``.

    For every URI that appears as an **object** in ``data_graph`` but
    is not typed there, look up its ``rdf:type`` triples in
    ``ontology_graph`` and add them to the returned graph.  A referenced
    URI the record also states something about (a test's
    ``dyn:hasEchoSpeed`` on its transmission bar) is stubbed too; until
    2026-12-10 any subject was skipped, which no stored record told
    apart (none had an untyped IRI subject).  :func:`record_subjects`
    keeps such a node out of the gate's scope.
    Callers feed the augmented graph to
    :meth:`InputContract.validate_graph` with ``merge_ontology=False``
    so SHACL has just enough type information to resolve
    ``sh:class`` constraints on cross-references — without paying the
    cost of merging the entire ontology into the validation target.

    The original ``data_graph`` is not mutated; the augmented graph is
    a fresh copy.

    Parameters
    ----------
    data_graph : rdflib.Graph
        The write-time graph being validated (e.g. the merged + URI-
        renamed SHPB export graph).
    ontology_graph : rdflib.Graph
        Source of canonical type assertions for catalog individuals —
        typically :attr:`OntologyManager.graph`.

    Returns
    -------
    rdflib.Graph
        A copy of ``data_graph`` plus ``(uri, rdf:type, Class)`` stubs
        for each catalog URI it references.  No other ontology triples
        leak in.

    Notes
    -----
    Mirrors :func:`augment_with_cross_refs` used by the calibration
    export page (per-file with type_index built across all per-file
    graphs); this variant takes the ontology graph directly because
    SHPB validates a single in-memory graph rather than a tree of
    on-disk files.
    """
    augmented = Graph()
    for triple in data_graph:
        augmented.add(triple)
    for _, _, obj in data_graph:
        if not isinstance(obj, URIRef):
            continue
        if (obj, RDF.type, None) in data_graph:
            continue
        for type_obj in ontology_graph.objects(obj, RDF.type):
            augmented.add((obj, RDF.type, type_obj))
    return augmented


def record_subjects(data_graph: Graph) -> set[str]:
    """
    The subjects a record owns: its blank nodes and the IRIs it types.

    An IRI the record states something about without typing it is a
    node defined elsewhere that the record refers to: a test's
    ``dyn:hasEchoSpeed`` value on its transmission bar, a catalog entry.
    It stays out of the gate's scope (its creation stamps and its other
    properties are its own record's), while the value node the record
    states is a blank node and is validated.  On the stored data tree of
    2026-12-10 (1215 files) no record had an untyped IRI subject before
    the echo-speed statements.

    Parameters
    ----------
    data_graph : rdflib.Graph
        One record (a save) or one record chunk (``dynamat --validate``).

    Returns
    -------
    set of str
        Subjects to report results for (``scope_subjects``).
    """
    return {str(s) for s in set(data_graph.subjects())
            if not isinstance(s, URIRef) or (s, RDF.type, None) in data_graph}


# ----------------------------------------------------------------------
# InputContract
# ----------------------------------------------------------------------


class InputContract:
    """
    Façade over ``pyshacl.validate`` for cross-file SHACL validation.

    Used by the GUI form save gate
    (:func:`dynamat.gui.parsers.rdf_core.validate_graph`), the analysis
    wizards' write-time export gates, and the ``dynamat --validate``
    data-tree pass
    (:func:`dynamat.ontology.tree_validation.validate_data_tree`).

    Holds a single ``ontology_graph`` — typically
    :attr:`OntologyManager.graph`, which already contains every shape
    the platform ships, every class definition, and every catalog
    individual. The same graph plays both the SHACL role (pyshacl
    filters by ``sh:NodeShape``) and the type-resolution role (so
    ``sh:class`` constraints find catalog individuals like
    ``dyn:Metric_TC`` typed as ``dqv:Metric``).  pyshacl runs those
    shapes plus the storage-unit shapes generated from the graph's
    ``dyn:hasUnit`` / ``qudt:hasQuantityKind`` annotations.

    Parameters
    ----------
    ontology_graph : rdflib.Graph
        Graph containing shapes plus class-individual definitions.
        Pass :attr:`OntologyManager.graph` in production; tests can
        build a Graph directly from selected TTL files.
    rule_evaluator : RuleEvaluator or None, optional
        Executor of the ``gui:`` form rules; when set, every validation
        also runs the rule-conformance check.  :meth:`from_ontology_manager`
        supplies one; a contract built on a bare graph runs SHACL only.

    Attributes
    ----------
    ontology_graph : rdflib.Graph
        The ontology graph passed at construction.
    rule_evaluator : RuleEvaluator or None
        The form-rule executor, or ``None``.

    See Also
    --------
    dynamat.gui.widgets.analysis.shared.AnalysisStateBase : Source of
        the data graph passed to the wizard save gate.
    dynamat.ontology.tree_validation.validate_data_tree : Data-tree
        consumer.
    ValidationReport : Structured return type of :meth:`validate_graph`.

    Examples
    --------
    >>> from dynamat.ontology.manager import OntologyManager  # doctest: +SKIP
    >>> contract = InputContract.from_ontology_manager(OntologyManager())  # doctest: +SKIP
    >>> report = contract.validate_graph(test_data_graph)  # doctest: +SKIP
    >>> if not report.conforms:  # doctest: +SKIP
    ...     for err in report.errors:  # doctest: +SKIP
    ...         print(err.message)  # doctest: +SKIP
    """

    def __init__(
        self,
        ontology_graph: Graph,
        rule_evaluator: "RuleEvaluator | None" = None,
    ) -> None:
        self.ontology_graph = ontology_graph
        self.rule_evaluator = rule_evaluator
        # ``parents_of`` is the immediate-subclass map derived from the
        # ontology graph's ``rdfs:subClassOf`` triples — invariant
        # across validate_graph calls.  Built lazily on first
        # invocation so test fixtures that build minimal ontology
        # graphs don't pay for it at construction.
        self._parents_of: dict[URIRef, set[URIRef]] | None = None
        # Ontology shapes plus the shapes generated from its storage-unit
        # annotations (generated_shapes); built lazily, invariant per graph.
        self._shapes_graph: Graph | None = None
        # Variants of the shapes graph with stage shapes active
        # (record_stages); one per distinct set of stage shapes.
        self._stage_shapes_graphs: dict[frozenset[str], Graph] = {}

    @classmethod
    def from_ontology_manager(
        cls, ontology_manager: "OntologyManager"
    ) -> "InputContract":
        """
        Build a rule-aware contract from a loaded :class:`OntologyManager`.

        The production constructor: every gate holds an
        :class:`OntologyManager`, and only a contract built here carries
        the :class:`~dynamat.ontology.rules.rule_evaluator.RuleEvaluator`
        that enforces the ``gui:`` form rules (it needs the manager's
        form metadata, catalog individuals and unit façade).

        Parameters
        ----------
        ontology_manager : OntologyManager
            A loaded ontology manager.

        Returns
        -------
        InputContract
            Contract using the manager's graph for SHACL + type
            resolution, and the manager for the rule check.

        Notes
        -----
        The evaluator is imported here, not at module level: loading
        :mod:`dynamat.ontology.rules` at import time would close a cycle
        through :mod:`dynamat.ontology`'s ``__init__`` (which imports
        this module).  Construction is cheap; the rules are parsed on
        the first validation.
        """
        from dynamat.ontology.rules.rule_evaluator import (  # lazy: see Notes
            RuleEvaluator,
        )

        return cls(
            ontology_graph=ontology_manager.graph,
            rule_evaluator=RuleEvaluator(ontology_manager),
        )

    def validate_graph(
        self,
        data_graph: Graph,
        *,
        allow_warnings: bool = True,
        scope_to_data: bool = True,
        merge_ontology: bool = True,
        scope_subjects: set[str] | None = None,
        stage_shapes: Iterable[str] = (),
    ) -> ValidationReport:
        """
        Validate a data graph against the loaded ontology.

        Triples from ``ontology_graph`` are merged into a working copy
        of ``data_graph`` before validation so that ``sh:class``
        constraints resolve against typed catalog individuals (e.g.
        ``dyn:Metric_TC`` typed as ``dqv:Metric``). The original
        ``data_graph`` is not mutated.

        Selective inference is performed before validation: explicit
        ``rdf:type`` triples are added for every ancestor in the
        ``rdfs:subClassOf`` chain of each typed instance. Pyshacl is
        then invoked with ``inference='none'``. This sidesteps pyshacl's
        full RDFS inference, which would also process ``rdfs:domain``
        declarations and falsely type instances as members of every
        domain class declared on each property they use (16 properties
        in ``class_properties/`` carry multi-domain declarations).
        Subclass walking still works for ``sh:class`` because the
        ancestor types are explicitly present in the merged graph.

        By default the report is scoped to focus nodes present in
        ``data_graph`` — pre-existing catalog data quality issues
        surfaced by the merge are filtered out, since the wizard user
        can only fix what they wrote. The overall ``conforms`` flag
        is recomputed against the in-scope violations only.

        Parameters
        ----------
        data_graph : rdflib.Graph
            The graph to validate — typically a serialised
            :class:`AnalysisStateBase` ready for write.
        allow_warnings : bool, optional
            When ``True`` (default), shapes with ``sh:Warning`` severity
            don't fail the conformance verdict. Mirrors the SHPB
            writer's existing behaviour.
        scope_to_data : bool, optional
            When ``True`` (default), restrict the returned report to
            violations whose focus node is a subject of ``data_graph``.
            Set ``False`` to surface every violation pyshacl reports,
            including those against catalog individuals — useful for
            ontology auditing, not for wizard save gates.
        merge_ontology : bool, optional
            When ``True`` (default), merge the whole ontology graph into
            the working copy before validating. Pass ``False`` when the
            caller has pre-augmented ``data_graph`` with
            :func:`augment_with_external_types`: only the data graph (plus
            its subclass closure) is validated, which is the fast path
            every production caller uses.
        scope_subjects : set of str, optional
            Focus nodes (``str`` of URI or BNode) the report is scoped
            to when ``scope_to_data`` is ``True``. Defaults to the
            subjects of ``data_graph``; pre-augmented callers pass the
            subjects of the graph *before* augmentation so the injected
            type stubs do not bring catalog URIs into scope.
        stage_shapes : iterable of str, optional
            Stage shapes to activate for this validation (a record saved
            complete only up to an earlier stage, such as an SHPB test's
            setup record: ``dyn:SHPBCompressionSetupShape``).  Each one's
            ``dyn:replacesShape`` targets are deactivated and it takes
            their class targets; see :mod:`dynamat.ontology.record_stages`.
            Default: none, the full shapes.

        Returns
        -------
        ValidationReport
            Structured report with severity-sliced accessors.  With a
            :attr:`rule_evaluator`, the form-rule results for the same
            scope (every subject of *data_graph* when ``scope_to_data``
            is ``False``) follow the SHACL results and count toward
            ``conforms``.

        Notes
        -----
        Imports ``pyshacl`` lazily so the module loads without it
        installed; the attempt only fails when validation is actually
        invoked.

        We deliberately do NOT pass pyshacl's ``ont_graph`` parameter
        on top of the merged data graph — that combination causes
        pyshacl 0.30 to mis-validate ``sh:node`` constraints on BNodes
        (observed against ``QuantityValueShape``).
        """
        from pyshacl import validate  # lazy: avoid pyshacl import cost on module load

        # When the caller has pre-augmented the data graph with the
        # minimal rdf:type stubs needed for sh:class resolution (see
        # ``augment_with_external_types``), skip the full ontology
        # merge.  The merge is what makes naive validation slow — it
        # turns every catalog individual (thousands) into a SHACL
        # focus node, even though scope_to_data discards their
        # violations.  Pre-augmented callers save the SHACL pass from
        # touching catalog data at all (10-min → seconds for SHPB
        # exports; calibration measured 298 s → 1 s on 3-seed
        # ensembles).
        if data_graph is self.ontology_graph:
            effective_data = data_graph
        elif not merge_ontology:
            # Copy so the subclass closure doesn't mutate the caller's
            # graph.  Still cheap: this branch is the fast path
            # precisely because data_graph is small.
            effective_data = Graph()
            effective_data += data_graph
            self._add_subclass_closure(effective_data, parents_of=self._get_parents_of())
        else:
            effective_data = Graph()
            effective_data += data_graph
            effective_data += self.ontology_graph
            self._add_subclass_closure(effective_data, parents_of=self._get_parents_of())

        _, results_graph, results_text = validate(
            effective_data,
            shacl_graph=self._get_shapes_graph(stage_shapes),
            ont_graph=None,
            inference="none",
            abort_on_first=False,
            allow_warnings=allow_warnings,
            advanced=True,
            js=False,
        )

        violations = self._extract_violations(results_graph)

        if scope_to_data:
            # Caller-supplied scope_subjects wins — lets pre-augmented
            # callers pass the *original* (un-augmented) subjects so
            # injected rdf:type stubs for catalog URIs don't promote
            # those URIs into the in-scope set.
            if scope_subjects is None:
                scope_subjects = {str(s) for s in data_graph.subjects()}
            violations = [
                v for v in violations if v.focus_node in scope_subjects
            ]

        if self.rule_evaluator is not None:
            from dynamat.ontology.rule_conformance import (  # lazy: loads the rule engines
                check_rule_conformance,
            )

            rule_subjects = (
                scope_subjects if scope_to_data
                else {str(s) for s in data_graph.subjects()}
            )
            rule_violations = check_rule_conformance(
                data_graph, self.rule_evaluator, rule_subjects,
            )
            violations.extend(rule_violations)
            if rule_violations:
                results_text = (results_text or "") + _format_rule_text(rule_violations)

        # Recompute conforms against the (possibly scoped) violation set,
        # honouring allow_warnings so warnings don't block when allowed.
        blocking = [
            v for v in violations
            if v.severity == "Violation" or (v.severity == "Warning" and not allow_warnings)
        ]
        conforms = not blocking

        return ValidationReport(
            conforms=conforms,
            violations=violations,
            raw_text=results_text or "",
        )

    def _get_shapes_graph(self, stage_shapes: Iterable[str] = ()) -> Graph:
        """Lazy-build (and cache) the shapes graph pyshacl runs.

        With *stage_shapes*, the variant with those stage shapes active
        (:func:`~dynamat.ontology.record_stages.build_stage_shapes_graph`
        over the base graph), cached per set of stage shapes.

        The ontology graph plus
        :func:`~dynamat.ontology.generated_shapes.build_unit_conformance_shapes`
        over it: one shape per measurement property, holding a stored
        ``qudt:QuantityValue`` to the property's ``dyn:hasUnit`` and
        ``qudt:hasQuantityKind``, and the role shapes of
        :func:`~dynamat.ontology.generated_shapes.build_value_role_shapes`
        (the roles a property's values may play).
        A graph with no such annotations (a
        test fixture) is used as is, uncopied.  The copy is built once
        per contract (about 0.15 s for the shipped ontology) and never
        written back to the ontology graph, where form code reads
        shapes.
        """
        if self._shapes_graph is None:
            from dynamat.ontology.generated_shapes import (  # lazy: only when validating
                build_unit_conformance_shapes,
                build_value_role_shapes,
            )

            generated = build_unit_conformance_shapes(self.ontology_graph)
            generated += build_value_role_shapes(self.ontology_graph)
            if len(generated) == 0:
                self._shapes_graph = self.ontology_graph
            else:
                # pyshacl renders sh:class / sh:in values in its messages
                # through the shapes graph's prefixes ("dyn:User"), so the
                # copy carries the ontology's bindings, not rdflib's defaults.
                combined = Graph(bind_namespaces="none")
                for prefix, namespace in self.ontology_graph.namespaces():
                    combined.bind(prefix, namespace, override=True, replace=True)
                combined += self.ontology_graph
                combined += generated
                self._shapes_graph = combined
        key = frozenset(str(s) for s in stage_shapes)
        if not key:
            return self._shapes_graph
        if key not in self._stage_shapes_graphs:
            from dynamat.ontology.record_stages import (  # lazy: only for stage writes
                build_stage_shapes_graph,
            )

            self._stage_shapes_graphs[key] = build_stage_shapes_graph(
                self._shapes_graph, sorted(key),
            )
        return self._stage_shapes_graphs[key]

    def _get_parents_of(self) -> dict[URIRef, set[URIRef]]:
        """Lazy-build (and cache) the ontology's ``rdfs:subClassOf`` parent map.

        The map is derived from the ontology graph alone and is
        invariant across :meth:`validate_graph` calls — caching it on
        the contract eliminates the redundant walk that previously
        ran per validation (~once per TTL file in an ensemble export,
        which dominated the per-file SHACL pass).
        """
        if self._parents_of is None:
            parents: dict[URIRef, set[URIRef]] = {}
            for child, _, parent in self.ontology_graph.triples(
                (None, RDFS.subClassOf, None),
            ):
                if isinstance(child, URIRef) and isinstance(parent, URIRef):
                    parents.setdefault(child, set()).add(parent)
            self._parents_of = parents
        return self._parents_of

    @staticmethod
    def _add_subclass_closure(
        graph: Graph,
        *,
        parents_of: dict[URIRef, set[URIRef]] | None = None,
    ) -> None:
        """
        Mutate ``graph`` to include ancestor ``rdf:type`` triples.

        For every typed instance in ``graph``, walk the
        ``rdfs:subClassOf`` chain and assert ``rdf:type`` for each
        ancestor class. This makes ``sh:class`` constraints work
        against subclass instances under ``inference='none'`` without
        invoking the full RDFS rule set (which would also fire
        ``rdfs:domain`` inference and falsely multi-type instances
        whose properties carry multi-domain declarations).

        Parameters
        ----------
        graph : rdflib.Graph
            Graph to mutate. Typically the merged
            ``data_graph + ontology_graph`` working copy built inside
            :meth:`validate_graph`.
        parents_of : dict[URIRef, set[URIRef]] or None, optional
            Pre-built ``child class -> parent classes`` map.  When
            provided, skips the per-call rebuild from
            ``rdfs:subClassOf`` triples (the map is invariant across
            validations of the same ontology, so
            :meth:`_get_parents_of` caches it on the contract).  When
            ``None``, falls back to a one-shot rebuild from
            ``graph``'s own subClassOf triples — preserves the
            standalone-helper contract for ad-hoc callers / tests.
        """
        if parents_of is None:
            parents_of = {}
            for child, _, parent in graph.triples((None, RDFS.subClassOf, None)):
                if isinstance(child, URIRef) and isinstance(parent, URIRef):
                    parents_of.setdefault(child, set()).add(parent)

        def ancestors(cls: URIRef, seen: set[URIRef]) -> None:
            for parent in parents_of.get(cls, set()):
                if parent not in seen:
                    seen.add(parent)
                    ancestors(parent, seen)

        new_triples: list[tuple[URIRef, URIRef, URIRef]] = []
        for subject, _, cls in list(graph.triples((None, RDF.type, None))):
            if isinstance(cls, URIRef):
                acc: set[URIRef] = set()
                ancestors(cls, acc)
                for ancestor in acc:
                    new_triples.append((subject, RDF.type, ancestor))

        for triple in new_triples:
            graph.add(triple)

    @staticmethod
    def _extract_violations(results_graph: Graph) -> list[ValidationViolation]:
        """
        Walk a pyshacl results graph into a flat violation list.

        Parameters
        ----------
        results_graph : rdflib.Graph
            The ``sh:ValidationReport`` graph returned by pyshacl.

        Returns
        -------
        list of ValidationViolation
            One entry per ``sh:ValidationResult`` node, normalised for
            wizard consumption.
        """
        violations: list[ValidationViolation] = []
        for result in results_graph.subjects(SH.resultSeverity, None):
            severity_iri = next(results_graph.objects(result, SH.resultSeverity), None)
            severity = (
                severity_iri.split("#", 1)[1]
                if severity_iri and "#" in str(severity_iri)
                else "Violation"
            )

            focus = next(results_graph.objects(result, SH.focusNode), None)
            path = next(results_graph.objects(result, SH.resultPath), None)
            message = next(results_graph.objects(result, SH.resultMessage), None)
            source = next(results_graph.objects(result, SH.sourceShape), None)
            value = next(results_graph.objects(result, SH.value), None)

            violations.append(
                ValidationViolation(
                    severity=severity,
                    focus_node=str(focus) if focus is not None else "",
                    path=str(path) if path is not None else None,
                    message=str(message) if message is not None else "",
                    source_shape=str(source) if source is not None else None,
                    value=str(value) if value is not None else None,
                )
            )
        return violations


# ----------------------------------------------------------------------
# Cached factory
# ----------------------------------------------------------------------

# Module-level cache: (id(om), reload_count) → InputContract.
# Mirrors FormManager._form_cache's reload_count sentinel pattern
# (see MEMORY.md "Downstream cache invalidation").  Keyed by id(om)
# so different OntologyManager instances (e.g. in tests) get their
# own slots; keyed by reload_count so TTL reloads invalidate lazily
# on the next call without an observer/listener.
_CONTRACT_CACHE: dict[tuple[int, int], "InputContract"] = {}


def get_cached_contract(
    ontology_manager: "OntologyManager",
) -> "InputContract":
    """Return a session-cached :class:`InputContract` for ``ontology_manager``.

    The first call builds the contract (cost: one graph copy +
    ``_add_subclass_closure``).  Subsequent calls within the same
    ontology reload cycle return the cached object at O(1).  When
    ``ontology_manager.reload_count`` increments the stale entry is
    evicted and a fresh contract is built.

    The contract is stateless across :meth:`InputContract.validate_graph`
    calls — ``validate_graph`` builds a new working copy of the data
    graph on every invocation — so sharing the contract across
    concurrent callers is safe.

    Parameters
    ----------
    ontology_manager : OntologyManager
        A loaded ontology manager.

    Returns
    -------
    InputContract
        A contract backed by ``ontology_manager.graph``, possibly from
        cache.

    Notes
    -----
    A cache hit is also checked for graph identity
    (``contract.ontology_graph is ontology_manager.graph``). The key is
    ``id(ontology_manager)`` and the contract holds only the graph, so
    once a manager is garbage-collected a new manager can reuse its id
    at the same ``reload_count``; without the check it would be served
    a contract over the dead manager's graph. Test sessions that build
    several managers hit this; a single long-lived manager never does.
    """
    key = (id(ontology_manager), ontology_manager.reload_count)
    cached = _CONTRACT_CACHE.get(key)
    if cached is not None and cached.ontology_graph is not ontology_manager.graph:
        del _CONTRACT_CACHE[key]
    if key not in _CONTRACT_CACHE:
        # Evict any stale entries for this manager identity before inserting.
        stale = [k for k in _CONTRACT_CACHE if k[0] == id(ontology_manager)]
        for k in stale:
            del _CONTRACT_CACHE[k]
        _CONTRACT_CACHE[key] = InputContract.from_ontology_manager(ontology_manager)
    return _CONTRACT_CACHE[key]
