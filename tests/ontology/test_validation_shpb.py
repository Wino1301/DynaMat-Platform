"""Unit tests for the SHPB-specific SHACL rules in
``dynamat.ontology.shapes.shpb_compression_shapes``.

Tests build an SHPB graph that's deliberately *not* fully conforming —
the SHACL shape graph has grown over time (PulseDetectionParams,
DataSeries, AnalysisFile, etc. all have their own required fields) and
satisfying every shape just to test one rule is brittle. Instead, each
test mutates the graph to trigger or resolve ONE specific rule and
asserts the matching message is / isn't in the violation list — other
violations (orthogonal to the rule under test) are tolerated.

Validates that:
- ``hasPulseShaping = True`` without ``hasPulseShaper`` triggers the
  "Pulse shaper must be specified" violation; adding the shaper
  removes that specific violation.
- ``hasPulseShaping = False`` never triggers the pulse-shaper rule.
- ``hasLubrication`` is a plain ``xsd:boolean`` — adding ``True`` or
  ``False`` does NOT introduce any lubrication-related violation.

History note:
  The original tests asserted ``result.conforms is True`` for the
  "happy path" cases. That fails as soon as new SHACL shapes land
  (which they have — ``ReflectedDetectionRequiredConstraint``,
  ``PulseDetectionParamsShape``, ``DataSeriesShape``,
  ``AnalysisFileShape``), each requiring scaffolding the rule under
  test doesn't care about. Reframing to per-rule message assertions
  decouples each test from unrelated shape evolution.
"""

import pytest
from rdflib import (
    BNode, Graph, Literal, Namespace, URIRef,
    RDF, RDFS, XSD,
)

from dynamat.ontology import create_validator


QUDT = Namespace("http://qudt.org/schema/qudt/")


# ============================================================================
# Builder helper — minimal SHPB graph for rule-targeted testing
# ============================================================================

@pytest.fixture
def shpb_graph(ontology_manager):
    """An SHPB graph with core SHPBCompression fields populated.

    Deliberately *not* fully conforming — fixture only sets up the
    SHPBCompression-level fields that the rules under test interact
    with (test type, equipment links, specimen). Orthogonal shapes
    (PulseDetectionParams, DataSeries, etc.) are expected to fire
    their own violations, which the tests ignore."""
    g = Graph()
    dyn = ontology_manager.DYN
    test_uri = URIRef("https://dynamat.utep.edu/ontology#TEST-001")
    specimen_uri = URIRef("https://dynamat.utep.edu/ontology#SPN-001")

    g.add((test_uri, RDF.type, dyn.SHPBCompression))
    g.add((test_uri, dyn.hasTestID, Literal("TEST-2025-001")))
    g.add((test_uri, dyn.hasTestDate, Literal("2025-02-01", datatype=XSD.date)))
    g.add((test_uri, dyn.performedOn, specimen_uri))
    g.add((test_uri, dyn.hasUser, dyn.User_ErwinCazares))
    g.add((test_uri, dyn.hasIncidentBar, dyn.IncidentBar_C350_6ft))
    g.add((dyn.IncidentBar_C350_6ft, RDF.type, dyn.IncidentBar))
    g.add((test_uri, dyn.hasTransmissionBar, dyn.TransmissionBar_C350_6ft))
    g.add((dyn.TransmissionBar_C350_6ft, RDF.type, dyn.TransmissionBar))
    g.add((test_uri, dyn.hasStrikerBar, dyn.StrikerBar_C350_18in))
    g.add((dyn.StrikerBar_C350_18in, RDF.type, dyn.StrikerBar))

    velocity_bn = BNode()
    g.add((test_uri, dyn.hasStrikerVelocity, velocity_bn))
    g.add((velocity_bn, RDF.type, QUDT.QuantityValue))
    g.add((velocity_bn, QUDT.numericValue, Literal(15.0, datatype=XSD.double)))
    g.add((velocity_bn, QUDT.unit, URIRef("http://qudt.org/vocab/unit/M-PER-SEC")))
    g.add((velocity_bn, QUDT.hasQuantityKind,
           URIRef("http://qudt.org/vocab/quantitykind/Velocity")))

    g.add((test_uri, dyn.hasTestType, dyn.SpecimenTest))
    g.add((dyn.SpecimenTest, RDF.type, dyn.TestType))

    g.add((specimen_uri, RDF.type, dyn.Specimen))
    g.add((specimen_uri, dyn.hasSpecimenID, Literal("DYNML-AL-0001")))
    g.add((specimen_uri, dyn.hasMaterial, dyn.Al6061_T6))
    g.add((dyn.Al6061_T6, RDF.type, dyn.Material))
    g.add((dyn.Al6061_T6, RDFS.label, Literal("Aluminum 6061-T6")))
    g.add((dyn.Al6061_T6, dyn.hasMaterialName, Literal("Al6061-T6")))
    g.add((specimen_uri, dyn.hasSpecimenRole, dyn.TestSpecimen))
    g.add((specimen_uri, dyn.hasShape, dyn.Cylindrical))
    g.add((specimen_uri, dyn.hasCreatedBy, dyn.User_ErwinCazares))
    g.add((specimen_uri, dyn.hasCreatedDate,
           Literal("2025-01-01T12:00:00", datatype=XSD.dateTime)))
    g.add((specimen_uri, dyn.hasAppVersion, Literal("1.0.0")))

    return g, test_uri


def _has_message(result, fragment: str) -> bool:
    """Return True when any violation's message contains *fragment*."""
    return any(fragment in v.message for v in result.violations)


# ============================================================================
# Pulse-shaper conditional rule
# ============================================================================

class TestPulseShaperRule:
    """Rule: ``hasPulseShaping = True`` requires ``hasPulseShaper`` to
    point at a specific shaper individual. Lives in
    shpb_compression_shapes.ttl as a sh:SPARQLConstraint."""

    def test_pulse_shaping_without_shaper_triggers_rule(
        self, ontology_manager, shpb_graph,
    ):
        """The pulse-shaper-required violation fires when shaping is
        enabled but no shaper individual is linked."""
        g, test_uri = shpb_graph
        dyn = ontology_manager.DYN
        g.add((test_uri, dyn.hasPulseShaping, Literal(True)))

        result = create_validator(ontology_manager).validate(g)
        assert _has_message(result, "Pulse shaper must be specified"), (
            f"Pulse-shaper rule did not fire. Violations:\n  "
            + "\n  ".join(f"- {v.message}" for v in result.violations)
        )

    def test_pulse_shaping_with_shaper_resolves_rule(
        self, ontology_manager, shpb_graph,
    ):
        """Adding the shaper removes the pulse-shaper-required violation
        (other unrelated violations may still fire — we assert ONLY that
        the targeted rule no longer triggers)."""
        g, test_uri = shpb_graph
        dyn = ontology_manager.DYN
        g.add((test_uri, dyn.hasPulseShaping, Literal(True)))
        g.add((test_uri, dyn.hasPulseShaper, dyn.PulseShaper_CU101_3mm_381um))

        result = create_validator(ontology_manager).validate(g)
        assert not _has_message(result, "Pulse shaper must be specified")

    def test_no_pulse_shaping_no_shaper_rule_silent(
        self, ontology_manager, shpb_graph,
    ):
        """When ``hasPulseShaping = False``, the shaper requirement
        doesn't fire — the SPARQL constraint only targets True."""
        g, test_uri = shpb_graph
        dyn = ontology_manager.DYN
        g.add((test_uri, dyn.hasPulseShaping, Literal(False)))

        result = create_validator(ontology_manager).validate(g)
        assert not _has_message(result, "Pulse shaper must be specified")

    def test_unset_pulse_shaping_no_shaper_rule_silent(
        self, ontology_manager, shpb_graph,
    ):
        """Baseline (no hasPulseShaping triple at all): the shaper
        requirement doesn't fire."""
        g, _ = shpb_graph
        result = create_validator(ontology_manager).validate(g)
        assert not _has_message(result, "Pulse shaper must be specified")


# ============================================================================
# Lubrication boolean property
# ============================================================================

class TestLubricationBoolean:
    """``dyn:hasLubrication`` is a plain ``xsd:boolean`` flag — no
    SHACL constraint requires it nor restricts its values. Adding
    True / False must not introduce any lubrication-related violation."""

    def test_lubrication_true_no_new_violation(
        self, ontology_manager, shpb_graph,
    ):
        g, test_uri = shpb_graph
        dyn = ontology_manager.DYN

        before = len(create_validator(ontology_manager).validate(g).violations)
        g.add((test_uri, dyn.hasLubrication, Literal(True)))
        after_result = create_validator(ontology_manager).validate(g)

        # Adding the boolean must not increase the violation count
        assert len(after_result.violations) == before
        # And no message mentions lubrication
        assert not _has_message(after_result, "ubrication")  # case-tolerant

    def test_lubrication_false_no_new_violation(
        self, ontology_manager, shpb_graph,
    ):
        g, test_uri = shpb_graph
        dyn = ontology_manager.DYN

        before = len(create_validator(ontology_manager).validate(g).violations)
        g.add((test_uri, dyn.hasLubrication, Literal(False)))
        after_result = create_validator(ontology_manager).validate(g)

        assert len(after_result.violations) == before
        assert not _has_message(after_result, "ubrication")


# ============================================================================
# Window / shift source flags
# ============================================================================

class TestSourceFlags:
    """``dyn:hasWindowSource`` / ``dyn:hasShiftSource`` take ``"User"`` or
    ``"Computed"`` as the instance writer stores them: ``xsd:string``
    literals.  The shapes' ``sh:in`` lists were untyped until 2026-10-13,
    and an untyped literal is a different RDF term from the typed one the
    writer produces, so every newly detected window failed the gate."""

    @pytest.mark.parametrize("value, ok", [("User", True), ("Computed", True), ("Guessed", False)])
    @pytest.mark.parametrize("cls, prop, fragment", [
        ("PulseDetectionParams", "hasWindowSource", "Window source must be"),
        ("AlignmentParams", "hasShiftSource", "Shift source must be"),
    ])
    def test_writer_literals(self, ontology_manager, shpb_graph, cls, prop, fragment, value, ok):
        g, test_uri = shpb_graph
        dyn = ontology_manager.DYN
        node = URIRef(f"https://dynamat.utep.edu/ontology#TEST-001_{prop}")
        g.add((node, RDF.type, dyn[cls]))
        g.add((node, dyn[prop], Literal(value, datatype=XSD.string)))
        result = create_validator(ontology_manager).validate(g)
        assert _has_message(result, fragment) is not ok
