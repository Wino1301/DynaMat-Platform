"""Unit tests for dynamat.ontology.input_contract.

The SHACL-driven write-time validation gate is exercised against
**minimal synthetic graphs** rather than the full production ontology —
mirrors the per-rule message-assertion approach pinned by
``tests/ontology/test_validation_shpb.py``. Each test builds the
smallest shape + data pair needed to drive one behavior of the
``InputContract`` / ``ValidationReport`` / ``ValidationViolation``
contract.

Validates that:
- ``ValidationViolation`` is a frozen dataclass with the documented
  field set; ``path`` and ``source_shape`` default to None.
- ``ValidationReport.errors`` / ``warnings`` / ``infos`` filter
  ``violations`` by severity local-name.
- ``ValidationReport.__bool__`` returns ``conforms``.
- ``InputContract.from_ontology_manager`` adopts the manager's graph.
- ``validate_graph`` returns a ``ValidationReport`` whose ``conforms``
  flag reflects pyshacl's verdict on a conforming graph.
- A node failing a ``sh:minCount`` constraint produces a violation
  with severity ``"Violation"`` and the right focus_node / path.
- ``sh:Warning`` severity does NOT block conformance when
  ``allow_warnings=True`` (default); flipping the flag to ``False``
  promotes the warning into a blocking violation.
- ``scope_to_data=True`` (default) drops violations whose focus node
  is not a subject in the original data graph; ``scope_to_data=False``
  keeps them.
- ``validate_graph`` does not mutate the caller's ``data_graph``.
- ``record_subjects`` is a record's blank nodes and the IRIs it types: a
  catalog entry it only states a value on is not among them, and
  ``augment_with_external_types`` still types that entry.
- ``_add_subclass_closure`` adds ``rdf:type`` for every ancestor in
  the ``rdfs:subClassOf`` chain.
- ``_extract_violations`` parses each ``sh:ValidationResult`` into
  the normalised ``ValidationViolation`` shape, ``sh:value`` included;
  missing severity defaults to ``"Violation"``.
- ``ValidationReport.to_validation_result`` re-buckets by severity into
  the ``ValidationResult`` shape the GUI save gate returns, carrying
  focus node, path, value and source shape across.
- ``get_cached_contract`` reuses one contract per manager and reload,
  and rebuilds when a cached contract's graph is not the manager's
  current graph (an id reused after garbage collection).
- ``from_ontology_manager`` builds a rule-aware contract (a
  ``RuleEvaluator`` over the manager); direct construction has none and
  runs no form rules.
- The shapes graph pyshacl runs is the ontology graph plus the shapes
  generated from its ``dyn:hasUnit`` annotations, built once, cached,
  and never written back to the ontology graph; a graph with nothing to
  generate is used as is.
- A form-rule violation lands in the same report (blocking, with the
  rule as source shape, listed in ``raw_text``) and honours
  ``scope_subjects``.
"""

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from dynamat.ontology.input_contract import (
    InputContract,
    ValidationReport,
    ValidationViolation,
    augment_with_external_types,
    get_cached_contract,
    record_subjects,
)


SH = Namespace("http://www.w3.org/ns/shacl#")
EX = Namespace("http://example.org/test#")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def shape_graph() -> Graph:
    """Single shape: ``ex:WidgetShape`` requires ``ex:hasName`` once."""
    g = Graph()
    g.bind("sh", SH)
    g.bind("ex", EX)

    shape = EX.WidgetShape
    g.add((shape, RDF.type, SH.NodeShape))
    g.add((shape, SH.targetClass, EX.Widget))

    prop = BNode()
    g.add((shape, SH.property, prop))
    g.add((prop, SH.path, EX.hasName))
    g.add((prop, SH.minCount, Literal(1)))
    g.add((prop, SH.severity, SH.Violation))
    g.add((prop, SH.message, Literal("Widget must have a name")))
    return g


@pytest.fixture
def warning_shape_graph() -> Graph:
    """Shape that emits a ``sh:Warning`` (not a Violation)."""
    g = Graph()
    g.bind("sh", SH)
    g.bind("ex", EX)

    shape = EX.WidgetWarningShape
    g.add((shape, RDF.type, SH.NodeShape))
    g.add((shape, SH.targetClass, EX.Widget))

    prop = BNode()
    g.add((shape, SH.property, prop))
    g.add((prop, SH.path, EX.hasDescription))
    g.add((prop, SH.minCount, Literal(1)))
    g.add((prop, SH.severity, SH.Warning))
    g.add((prop, SH.message, Literal("Widget should have a description")))
    return g


@pytest.fixture
def conforming_data() -> Graph:
    """One instance with the required ``ex:hasName`` property."""
    g = Graph()
    g.add((EX.widget1, RDF.type, EX.Widget))
    g.add((EX.widget1, EX.hasName, Literal("alpha")))
    return g


@pytest.fixture
def violating_data() -> Graph:
    """One instance missing the required ``ex:hasName`` property."""
    g = Graph()
    g.add((EX.widget1, RDF.type, EX.Widget))
    return g


# ============================================================================
# ValidationViolation
# ============================================================================

class TestValidationViolation:
    """Frozen-dataclass field contract."""

    def test_construction_with_all_fields(self):
        v = ValidationViolation(
            severity="Violation",
            focus_node="http://example.org/x",
            path="http://example.org/p",
            message="bad",
            source_shape="http://example.org/Shape",
        )
        assert v.severity == "Violation"
        assert v.focus_node == "http://example.org/x"
        assert v.path == "http://example.org/p"
        assert v.message == "bad"
        assert v.source_shape == "http://example.org/Shape"

    def test_source_shape_defaults_to_none(self):
        v = ValidationViolation(
            severity="Violation",
            focus_node="x",
            path="p",
            message="m",
        )
        assert v.source_shape is None

    def test_value_defaults_to_none(self):
        v = ValidationViolation(
            severity="Violation", focus_node="x", path="p", message="m",
        )
        assert v.value is None

    def test_is_frozen(self):
        v = ValidationViolation(
            severity="Violation", focus_node="x", path=None, message="m",
        )
        with pytest.raises(Exception):  # FrozenInstanceError subclasses AttributeError
            v.severity = "Warning"


# ============================================================================
# ValidationReport
# ============================================================================

class TestValidationReport:
    """Severity slicing + bool sugar."""

    def test_construction_defaults(self):
        r = ValidationReport(conforms=True)
        assert r.conforms is True
        assert r.violations == []
        assert r.raw_text == ""

    def test_errors_filters_violation_severity(self):
        v_err = ValidationViolation("Violation", "a", None, "m")
        v_warn = ValidationViolation("Warning", "b", None, "m")
        v_info = ValidationViolation("Info", "c", None, "m")
        r = ValidationReport(conforms=False, violations=[v_err, v_warn, v_info])
        assert r.errors == [v_err]

    def test_warnings_filters_warning_severity(self):
        v_err = ValidationViolation("Violation", "a", None, "m")
        v_warn = ValidationViolation("Warning", "b", None, "m")
        r = ValidationReport(conforms=False, violations=[v_err, v_warn])
        assert r.warnings == [v_warn]

    def test_infos_filters_info_severity(self):
        v_info_1 = ValidationViolation("Info", "a", None, "m")
        v_info_2 = ValidationViolation("Info", "b", None, "m")
        v_err = ValidationViolation("Violation", "c", None, "m")
        r = ValidationReport(conforms=False, violations=[v_info_1, v_err, v_info_2])
        assert r.infos == [v_info_1, v_info_2]

    def test_bool_returns_conforms_true(self):
        assert bool(ValidationReport(conforms=True)) is True

    def test_bool_returns_conforms_false(self):
        assert bool(ValidationReport(conforms=False)) is False


class TestToValidationResult:
    """``ValidationReport`` -> ``ValidationResult`` (the GUI save-gate shape)."""

    def test_rebuckets_by_severity_and_carries_fields(self):
        from dynamat.ontology import ValidationResult, ValidationSeverity

        err = ValidationViolation(
            "Violation", "http://example.org/a", "http://example.org/p", "bad",
            source_shape="http://example.org/S", value="42",
        )
        warn = ValidationViolation("Warning", "http://example.org/b", None, "hmm")
        info = ValidationViolation("Info", "http://example.org/c", None, "fyi")
        report = ValidationReport(
            conforms=False, violations=[warn, err, info], raw_text="raw",
        )

        result = report.to_validation_result()

        assert isinstance(result, ValidationResult)
        assert result.conforms is False
        assert result.raw_report == "raw"
        assert [i.focus_node for i in result.violations] == ["http://example.org/a"]
        assert [i.focus_node for i in result.warnings] == ["http://example.org/b"]
        assert [i.focus_node for i in result.infos] == ["http://example.org/c"]
        issue = result.violations[0]
        assert issue.severity is ValidationSeverity.VIOLATION
        assert issue.result_path == "http://example.org/p"
        assert issue.message == "bad"
        assert issue.value == "42"
        assert issue.source_shape == "http://example.org/S"
        assert result.warnings[0].severity is ValidationSeverity.WARNING
        assert result.infos[0].severity is ValidationSeverity.INFO

    def test_empty_focus_node_maps_to_none(self):
        report = ValidationReport(
            conforms=False,
            violations=[ValidationViolation("Violation", "", None, "m")],
        )
        assert report.to_validation_result().violations[0].focus_node is None

    def test_warnings_only_report_stays_conforming(self):
        report = ValidationReport(
            conforms=True,
            violations=[ValidationViolation("Warning", "http://example.org/b", None, "m")],
        )
        result = report.to_validation_result()
        assert result.conforms is True
        assert result.has_blocking_issues() is False
        assert len(result.warnings) == 1


# ============================================================================
# InputContract — construction
# ============================================================================

class TestInputContractConstruction:
    """Direct construction + from_ontology_manager classmethod."""

    def test_constructor_stores_graph(self, shape_graph):
        contract = InputContract(ontology_graph=shape_graph)
        assert contract.ontology_graph is shape_graph
        assert contract.rule_evaluator is None

    def test_from_ontology_manager_adopts_graph(self, ontology_manager):
        contract = InputContract.from_ontology_manager(ontology_manager)
        assert contract.ontology_graph is ontology_manager.graph

    def test_from_ontology_manager_is_rule_aware(self, ontology_manager):
        from dynamat.ontology.rules.rule_evaluator import RuleEvaluator

        contract = InputContract.from_ontology_manager(ontology_manager)
        assert isinstance(contract.rule_evaluator, RuleEvaluator)
        assert contract.rule_evaluator.ontology_manager is ontology_manager


class TestGetCachedContract:
    """One contract per (manager, reload); stale graphs are never served."""

    class _FakeManager:
        def __init__(self, graph):
            self.graph = graph
            self.reload_count = 0

    def test_reuses_contract_for_same_manager(self, shape_graph):
        om = self._FakeManager(shape_graph)
        assert get_cached_contract(om) is get_cached_contract(om)

    def test_rebuilds_when_reload_count_changes(self, shape_graph):
        om = self._FakeManager(shape_graph)
        first = get_cached_contract(om)
        om.reload_count += 1
        assert get_cached_contract(om) is not first

    def test_rebuilds_when_graph_identity_changes(self, shape_graph):
        """Stand-in for a new manager reusing a collected manager's id at
        the same reload_count: the cache must not serve a contract over a
        graph the manager no longer holds."""
        om = self._FakeManager(shape_graph)
        first = get_cached_contract(om)
        om.graph = Graph()
        second = get_cached_contract(om)
        assert second is not first
        assert second.ontology_graph is om.graph


# ============================================================================
# InputContract.validate_graph
# ============================================================================

class TestValidateGraph:
    """End-to-end SHACL gating against minimal synthetic graphs."""

    def test_conforming_graph_passes(self, shape_graph, conforming_data):
        contract = InputContract(shape_graph)
        report = contract.validate_graph(conforming_data)
        assert report.conforms is True
        assert report.errors == []

    def test_violating_graph_fails(self, shape_graph, violating_data):
        contract = InputContract(shape_graph)
        report = contract.validate_graph(violating_data)
        assert report.conforms is False
        assert len(report.errors) >= 1
        # focus_node should be the violating subject
        assert any(
            v.focus_node == str(EX.widget1) for v in report.errors
        )

    def test_returns_validation_report_type(self, shape_graph, conforming_data):
        contract = InputContract(shape_graph)
        report = contract.validate_graph(conforming_data)
        assert isinstance(report, ValidationReport)

    def test_warning_does_not_block_by_default(
        self, warning_shape_graph, violating_data
    ):
        # Warning shape on a graph that lacks the warned property:
        # allow_warnings=True (default) → conforms stays True.
        contract = InputContract(warning_shape_graph)
        report = contract.validate_graph(violating_data)
        assert report.conforms is True
        assert len(report.warnings) >= 1

    def test_warning_blocks_when_allow_warnings_false(
        self, warning_shape_graph, violating_data
    ):
        contract = InputContract(warning_shape_graph)
        report = contract.validate_graph(violating_data, allow_warnings=False)
        assert report.conforms is False

    def test_scope_to_data_filters_out_of_scope_violations(
        self, shape_graph, violating_data
    ):
        # Add a second violating instance to the *ontology graph* — it
        # should be filtered out when scope_to_data=True because its
        # subject is not in data_graph.
        ontology = Graph()
        ontology += shape_graph
        ontology.add((EX.catalog_widget, RDF.type, EX.Widget))  # missing hasName

        contract = InputContract(ontology)
        report = contract.validate_graph(violating_data, scope_to_data=True)
        focus_nodes = {v.focus_node for v in report.violations}
        assert str(EX.widget1) in focus_nodes
        assert str(EX.catalog_widget) not in focus_nodes

    def test_scope_to_data_false_keeps_all_violations(
        self, shape_graph, violating_data
    ):
        ontology = Graph()
        ontology += shape_graph
        ontology.add((EX.catalog_widget, RDF.type, EX.Widget))

        contract = InputContract(ontology)
        report = contract.validate_graph(violating_data, scope_to_data=False)
        focus_nodes = {v.focus_node for v in report.violations}
        assert str(EX.widget1) in focus_nodes
        assert str(EX.catalog_widget) in focus_nodes

    def test_does_not_mutate_input_data_graph(
        self, shape_graph, conforming_data
    ):
        before = len(conforming_data)
        contract = InputContract(shape_graph)
        contract.validate_graph(conforming_data)
        assert len(conforming_data) == before


# ============================================================================
# InputContract._add_subclass_closure (static helper)
# ============================================================================

class TestRecordSubjects:
    """A record that states a value on a catalog entry (a test's ``dyn:hasEchoSpeed`` on its bar)."""

    EX = Namespace("http://example.org/")

    @pytest.fixture
    def record(self):
        g, node = Graph(), BNode()
        g.add((self.EX.test, RDF.type, self.EX.Test))
        g.add((self.EX.test, self.EX.usesBar, self.EX.bar))
        g.add((self.EX.bar, self.EX.hasEchoSpeed, node))
        g.add((node, self.EX.value, Literal(4921.0)))
        return g, node

    def test_the_entry_is_not_the_records_its_value_is(self, record):
        g, node = record
        assert record_subjects(g) == {str(self.EX.test), str(node)}

    def test_the_entry_is_still_typed_for_the_gate(self, record):
        """``sh:class`` on the test's bar link needs it, though the bar is a subject of the record."""
        g, _node = record
        catalog = Graph()
        catalog.add((self.EX.bar, RDF.type, self.EX.Bar))
        catalog.add((self.EX.bar, RDFS.label, Literal("a bar")))
        catalog.add((self.EX.test, RDF.type, self.EX.Other))
        augmented = augment_with_external_types(g, catalog)
        assert set(augmented) - set(g) == {(self.EX.bar, RDF.type, self.EX.Bar)}


class TestAddSubclassClosure:
    """Selective subclass inference — adds ancestor ``rdf:type`` triples."""

    def test_adds_direct_parent_type(self):
        g = Graph()
        g.add((EX.Animal, RDFS.subClassOf, EX.Thing))
        g.add((EX.fido, RDF.type, EX.Animal))

        InputContract._add_subclass_closure(g)

        assert (EX.fido, RDF.type, EX.Thing) in g

    def test_walks_multi_level_chain(self):
        g = Graph()
        g.add((EX.Dog, RDFS.subClassOf, EX.Animal))
        g.add((EX.Animal, RDFS.subClassOf, EX.Thing))
        g.add((EX.fido, RDF.type, EX.Dog))

        InputContract._add_subclass_closure(g)

        assert (EX.fido, RDF.type, EX.Animal) in g
        assert (EX.fido, RDF.type, EX.Thing) in g

    def test_handles_cycles_without_infinite_loop(self):
        # Self-loop subClassOf — the seen-set in the recursion must
        # prevent the walk from re-entering.
        g = Graph()
        g.add((EX.A, RDFS.subClassOf, EX.A))
        g.add((EX.thing, RDF.type, EX.A))

        InputContract._add_subclass_closure(g)
        # No assertion needed beyond "does not hang or raise."

    def test_no_change_when_no_subclass_chain(self):
        g = Graph()
        g.add((EX.thing, RDF.type, EX.A))
        before = len(g)

        InputContract._add_subclass_closure(g)

        assert len(g) == before

    def test_ignores_bnode_classes(self):
        # rdf:type of a BNode (e.g. a quantity value BNode shape) — the
        # implementation only acts on URIRef class targets.
        g = Graph()
        bn = BNode()
        g.add((EX.x, RDF.type, bn))
        g.add((bn, RDFS.subClassOf, EX.Parent))  # ignored: bn is not URIRef child
        before = len(g)

        InputContract._add_subclass_closure(g)

        assert len(g) == before


# ============================================================================
# InputContract._extract_violations (static helper)
# ============================================================================

class TestExtractViolations:
    """Pyshacl ``sh:ValidationResult`` → ``ValidationViolation`` parser."""

    def _build_result(self, severity, focus, path, message, source):
        g = Graph()
        result = BNode()
        g.add((result, SH.resultSeverity, severity))
        g.add((result, SH.focusNode, focus))
        if path is not None:
            g.add((result, SH.resultPath, path))
        g.add((result, SH.resultMessage, message))
        if source is not None:
            g.add((result, SH.sourceShape, source))
        return g

    def test_parses_all_fields(self):
        results = self._build_result(
            severity=SH.Violation,
            focus=EX.widget1,
            path=EX.hasName,
            message=Literal("missing name"),
            source=EX.WidgetShape,
        )
        violations = InputContract._extract_violations(results)
        assert len(violations) == 1
        v = violations[0]
        assert v.severity == "Violation"
        assert v.focus_node == str(EX.widget1)
        assert v.path == str(EX.hasName)
        assert v.message == "missing name"
        assert v.source_shape == str(EX.WidgetShape)

    def test_parses_value(self):
        results = self._build_result(
            severity=SH.Violation,
            focus=EX.widget1,
            path=EX.hasOwner,
            message=Literal("wrong class"),
            source=None,
        )
        result = next(results.subjects(SH.resultSeverity, None))
        results.add((result, SH.value, EX.someone))
        violations = InputContract._extract_violations(results)
        assert violations[0].value == str(EX.someone)

    def test_value_defaults_to_none_when_absent(self):
        results = self._build_result(
            severity=SH.Violation,
            focus=EX.widget1,
            path=EX.hasName,
            message=Literal("missing name"),
            source=None,
        )
        assert InputContract._extract_violations(results)[0].value is None

    def test_path_defaults_to_none_when_absent(self):
        results = self._build_result(
            severity=SH.Warning,
            focus=EX.widget1,
            path=None,
            message=Literal("oops"),
            source=None,
        )
        violations = InputContract._extract_violations(results)
        assert violations[0].path is None
        assert violations[0].source_shape is None

    def test_severity_parsed_as_local_name(self):
        results = self._build_result(
            severity=SH.Info,
            focus=EX.widget1,
            path=EX.hasFoo,
            message=Literal(""),
            source=None,
        )
        violations = InputContract._extract_violations(results)
        assert violations[0].severity == "Info"

    def test_empty_results_graph_returns_empty_list(self):
        assert InputContract._extract_violations(Graph()) == []

    def test_multiple_results_each_become_a_violation(self):
        g = Graph()
        for i, sev in enumerate([SH.Violation, SH.Warning, SH.Info]):
            result = BNode()
            g.add((result, SH.resultSeverity, sev))
            g.add((result, SH.focusNode, URIRef(f"http://example.org/n{i}")))
            g.add((result, SH.resultMessage, Literal(f"m{i}")))

        violations = InputContract._extract_violations(g)
        assert len(violations) == 3
        assert {v.severity for v in violations} == {"Violation", "Warning", "Info"}


# ============================================================================
# Generated shapes + form-rule conformance at the gate
# ============================================================================

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT_NS = Namespace("http://qudt.org/schema/qudt/")


def _cylinder_with_width(subject: URIRef) -> Graph:
    """A cylinder specimen carrying a width gui:specimen_c005 hides."""
    g = Graph()
    g.add((subject, RDF.type, DYN.Specimen))
    g.add((subject, DYN.hasShape, DYN.CylindricalShape))
    node = BNode()
    g.add((subject, DYN.hasOriginalWidth, node))
    g.add((node, RDF.type, QUDT_NS.QuantityValue))
    g.add((node, QUDT_NS.numericValue, Literal(3.0, datatype=XSD.double)))
    return g


class TestShapesGraph:
    """The shapes pyshacl runs: ontology shapes + generated unit shapes."""

    def test_graph_without_unit_annotations_is_used_as_is(self, shape_graph):
        contract = InputContract(shape_graph)
        assert contract._get_shapes_graph() is shape_graph

    def test_generated_shapes_are_added_without_touching_the_ontology(self, ontology_manager):
        contract = InputContract.from_ontology_manager(ontology_manager)
        before = len(ontology_manager.graph)
        shapes = contract._get_shapes_graph()
        assert shapes is not ontology_manager.graph
        assert len(shapes) > before
        assert len(ontology_manager.graph) == before
        assert contract._get_shapes_graph() is shapes        # cached


class TestRuleConformanceAtTheGate:
    """Rule results join the SHACL report; scope applies to them too."""

    def test_rule_violation_blocks_and_is_reported(self, ontology_manager):
        contract = InputContract.from_ontology_manager(ontology_manager)
        report = contract.validate_graph(_cylinder_with_width(DYN.IC_S1), merge_ontology=False)
        rule_errors = [v for v in report.errors
                       if v.source_shape == "https://dynamat.utep.edu/ontology/gui#specimen_c005"]
        assert [v.path for v in rule_errors] == [str(DYN.hasOriginalWidth)]
        assert report.conforms is False
        assert "Form-rule conformance" in report.raw_text

    def test_rule_check_honours_scope_subjects(self, ontology_manager):
        contract = InputContract.from_ontology_manager(ontology_manager)
        report = contract.validate_graph(
            _cylinder_with_width(DYN.IC_S2), merge_ontology=False, scope_subjects=set(),
        )
        assert report.violations == []

    def test_contract_without_evaluator_runs_no_rules(self, ontology_manager):
        contract = InputContract(ontology_manager.graph)
        report = contract.validate_graph(_cylinder_with_width(DYN.IC_S3), merge_ontology=False)
        assert not any((v.source_shape or "").startswith(
            "https://dynamat.utep.edu/ontology/gui#") for v in report.violations)
