"""
SHACL-driven write-time validation gate for analysis wizards.

Role
----
Wraps ``pyshacl.validate`` behind a small façade so wizards have a
single integration point for the write-time contract check. Loads
shapes from any combination of file paths, RDFLib graphs, or an
``OntologyManager`` and exposes a structured :class:`ValidationReport`
that maps SHACL ``sh:severity`` levels onto wizard UX behaviour:
violations block save, warnings prompt, infos pass through silently.

This is the third tier of the three-tier validation cadence (after
widget-level checks and slot-dependency checks); see
``project_widgets_refactor_plan.md`` for the full design.

Ontology Terms
--------------
- ``dyn:SHPBCompressionShape`` — example pathway shape consumed by the gate
- ``dyn:ReflectedDetectionRequiredConstraint`` — example conditional
  business rule fired by the gate for non-elastic SHPB tests

Related Modules
---------------
- :mod:`dynamat.ontology.manager` — supplies the loaded shapes graph
- :mod:`dynamat.gui.widgets.analysis.shared.analysis_state` — state
  whose serialised graph is fed into the gate
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from rdflib import Graph
from rdflib.namespace import Namespace

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

SH = Namespace("http://www.w3.org/ns/shacl#")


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
    """

    severity: str
    focus_node: str
    path: str | None
    message: str
    source_shape: str | None = None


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
        Overall pass/fail verdict from pyshacl.
    violations : list of ValidationViolation
        All raised results, regardless of severity, in the order
        pyshacl reported them.
    raw_text : str
        The pyshacl human-readable report text. Useful for logs and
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


# ----------------------------------------------------------------------
# InputContract
# ----------------------------------------------------------------------


class InputContract:
    """
    Façade over ``pyshacl.validate`` for analysis-wizard write-time gating.

    Bundles a shapes graph and an optional ontology graph (needed when
    shapes use ``sh:class`` constraints against typed individuals living
    outside the test data) and exposes a single :meth:`validate_graph`
    entry point that returns a structured :class:`ValidationReport`.

    Parameters
    ----------
    shapes_graph : rdflib.Graph
        Graph containing every ``sh:NodeShape`` to apply.
    ontology_graph : rdflib.Graph or None, optional
        Optional graph containing class-individual definitions referenced
        by ``sh:class`` constraints (e.g. ``dyn:SeriesType`` instances).
        Falls back to ``None`` when the test data is self-contained.

    Attributes
    ----------
    shapes_graph : rdflib.Graph
        Shapes graph passed at construction.
    ontology_graph : rdflib.Graph or None
        Optional ontology graph passed at construction.

    See Also
    --------
    AnalysisStateBase : Source of the data graph passed to the gate.
    ValidationReport : Structured return type of :meth:`validate_graph`.

    Examples
    --------
    >>> from dynamat.ontology.manager import OntologyManager  # doctest: +SKIP
    >>> om = OntologyManager()  # doctest: +SKIP
    >>> contract = InputContract.from_ontology_manager(om)  # doctest: +SKIP
    >>> report = contract.validate_graph(some_test_graph)  # doctest: +SKIP
    >>> report.conforms  # doctest: +SKIP
    True
    """

    def __init__(
        self,
        shapes_graph: Graph,
        ontology_graph: Graph | None = None,
    ) -> None:
        self.shapes_graph = shapes_graph
        self.ontology_graph = ontology_graph

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_ontology_manager(
        cls, ontology_manager: "OntologyManager"
    ) -> "InputContract":
        """
        Build a contract from a loaded :class:`OntologyManager`.

        ``OntologyManager.graph`` already contains every shape the
        platform ships (it parses ``shapes/*.ttl`` during ontology
        load), plus all class-individual definitions. The same graph
        is passed for both the shapes role and the ontology role —
        pyshacl filters by ``sh:NodeShape`` so the catalog data riding
        along is harmless.

        Parameters
        ----------
        ontology_manager : OntologyManager
            A loaded ontology manager.

        Returns
        -------
        InputContract
            Contract using the manager's graph for both shapes and
            class-individual resolution.
        """
        return cls(
            shapes_graph=ontology_manager.graph,
            ontology_graph=ontology_manager.graph,
        )

    @classmethod
    def from_shape_files(
        cls,
        shape_paths: list[Path | str],
        ontology_paths: list[Path | str] | None = None,
    ) -> "InputContract":
        """
        Build a contract by parsing TTL files from disk.

        Convenience for tests and tooling that don't want to spin up a
        full :class:`OntologyManager`.

        Parameters
        ----------
        shape_paths : list of Path or str
            TTL files containing ``sh:NodeShape`` definitions.
        ontology_paths : list of Path or str, optional
            TTL files containing class-individual definitions referenced
            by ``sh:class`` constraints. Omit when the test data is
            self-contained.

        Returns
        -------
        InputContract
            Contract built from the parsed files.
        """
        shapes = Graph()
        for path in shape_paths:
            shapes.parse(str(path), format="turtle")

        ontology: Graph | None = None
        if ontology_paths:
            ontology = Graph()
            for path in ontology_paths:
                ontology.parse(str(path), format="turtle")

        return cls(shapes_graph=shapes, ontology_graph=ontology)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_graph(
        self,
        data_graph: Graph,
        *,
        allow_warnings: bool = True,
        inference: str = "rdfs",
    ) -> ValidationReport:
        """
        Validate a data graph against the loaded shapes.

        When an ``ontology_graph`` was supplied at construction, its
        triples are merged into a working copy of ``data_graph`` before
        validation so that ``sh:class`` constraints can resolve the
        types of value nodes that live in the ontology (e.g.
        ``dyn:Metric_TC`` typed as ``dqv:Metric`` in
        ``class_individuals/metrics_individuals.ttl``). The original
        ``data_graph`` is not mutated.

        Parameters
        ----------
        data_graph : rdflib.Graph
            The graph to validate (typically a serialised
            :class:`AnalysisStateBase` ready for write).
        allow_warnings : bool, optional
            When ``True`` (default), shapes with ``sh:Warning`` severity
            don't fail the conformance verdict. Mirrors the SHPB writer's
            existing behaviour.
        inference : str, optional
            pyshacl inference mode. Defaults to ``"rdfs"`` so that
            ``sh:class`` constraints resolve through subclass hierarchy.
            Pass ``"none"`` to disable.

        Returns
        -------
        ValidationReport
            Structured report with severity-sliced accessors.

        Notes
        -----
        Imports ``pyshacl`` lazily so the module loads without it
        installed; the attempt only fails when validation is actually
        invoked.
        """
        from pyshacl import validate  # lazy: avoid pyshacl import cost on module load

        # Merge ontology triples (typing for catalog individuals) into a working
        # copy of the data graph so sh:class constraints resolve. We deliberately
        # do NOT pass ont_graph to pyshacl on top of this — that combination
        # causes pyshacl to mis-validate sh:node constraints on BNodes (observed
        # against QuantityValueShape).
        effective_data = data_graph
        if self.ontology_graph is not None and self.ontology_graph is not data_graph:
            effective_data = Graph()
            effective_data += data_graph
            effective_data += self.ontology_graph

        conforms, results_graph, results_text = validate(
            effective_data,
            shacl_graph=self.shapes_graph,
            ont_graph=None,
            inference=inference,
            abort_on_first=False,
            allow_warnings=allow_warnings,
            advanced=True,
            js=False,
        )

        violations = self._extract_violations(results_graph)
        return ValidationReport(
            conforms=bool(conforms),
            violations=violations,
            raw_text=results_text or "",
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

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

            violations.append(
                ValidationViolation(
                    severity=severity,
                    focus_node=str(focus) if focus is not None else "",
                    path=str(path) if path is not None else None,
                    message=str(message) if message is not None else "",
                    source_shape=str(source) if source is not None else None,
                )
            )
        return violations
