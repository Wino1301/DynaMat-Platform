"""SHACL tests for the computed-value provenance stamp (review finding H9).

Pins ``dyn:ComputedQuantityValueShape`` (``qudt_shapes.ttl``) and its
seven consumers on ``dyn:SHPBCompressionShape``
(``shpb_compression_shapes.ttl``). The SHPB wizard computes seven pulse
values and stamps each QuantityValue with ``dc:source
"Computed"^^xsd:string`` and ``prov:wasGeneratedBy`` the test
(commit 65822b29); the shape makes the stamp mandatory so a writer path
that forgets it fails at the export gate.

- The node shape has no target: it applies only through ``sh:node`` on
  the seven property shapes, so a test that lacks a pulse value is not
  touched and a typed value elsewhere (the gate's
  ``dyn:hasStrikerVelocity``) carries no obligation.
- ``dyn:hasStrikerVelocity`` takes one reading and one determined value,
  and the determined one is stamped (:class:`TestStrikerVelocityPair`).
- Each unstamped value gives one ``Violation`` on the test, path = the
  pulse property, message naming the value, even on the four pulse paths
  whose presence rule is only a ``Warning`` (the stamp lives in its own
  property shape). pyshacl nests the node shape's per-predicate results
  under it as ``sh:detail``; the gate extracts those too, focus = the QV
  blank node, path = the missing predicate.
- ``prov:wasGeneratedBy`` must be an IRI. The equipment page stamps the
  ``dyn:_val_equipment`` placeholder, which passes.
- The source must be the typed literal ``"Computed"^^xsd:string``: a plain
  ``"Computed"`` does not match ``sh:hasValue`` (rdflib keeps the two
  distinct), so writers and backfills must type it.

Validation runs the production save gate,
:func:`dynamat.gui.parsers.rdf_core.validate_graph`, on a minimal
``dyn:SHPBCompression`` graph. That graph fails unrelated shapes (no
specimen, no detection params, ...); every assertion filters to the
stamp messages.
"""

from __future__ import annotations

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.ontology.validation import ValidationIssue, ValidationSeverity

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QK = Namespace("http://qudt.org/vocab/quantitykind/")
PROV = Namespace("http://www.w3.org/ns/prov#")
DCT = Namespace("http://purl.org/dc/terms/")

_TEST = DYN.DYNML_TEST_0001_SHPBTest
_COMPUTED = Literal("Computed", datatype=XSD.string)

# The seven computed pulse values: (unit, quantity kind, display label
# used in the property shape's message).
_PULSE = {
    "hasPulseDuration": (UNIT.MilliSEC, QK.Time, "Pulse duration"),
    "hasPulseLength": (UNIT.MilliM, QK.Length, "Pulse length"),
    "hasPulseSpeed": (UNIT["M-PER-SEC"], QK.Velocity, "Pulse speed"),
    "hasPulseStrainAmplitude": (UNIT.UNITLESS, QK.Dimensionless, "Pulse strain amplitude"),
    "hasPulseStressAmplitude": (UNIT.MegaPA, QK.ForcePerArea, "Pulse stress amplitude"),
    "hasPulseRiseTime": (UNIT.MicroSEC, QK.Time, "Pulse rise time"),
    "hasMeasuredWaveSpeed": (UNIT["M-PER-SEC"], QK.Velocity, "Measured wave speed"),
}
# Presence rule is sh:Warning on these four; the stamp must still be a Violation.
_WARNING_PRESENCE = (
    "hasPulseDuration", "hasPulseLength",
    "hasPulseStrainAmplitude", "hasPulseStressAmplitude",
)
_OUTER_SUFFIX = "is not stamped as computed"
_NO_ACTIVITY = "Computed value has no activity"
_NO_SOURCE = "Computed value has no source"


def _qv(g: Graph, subject, prop: str, *, source=_COMPUTED, activity=None) -> BNode:
    """Attach a pulse QV to *subject*; ``None`` leaves a stamp predicate out."""
    unit, kind, _ = _PULSE.get(prop, (UNIT["M-PER-SEC"], QK.Velocity, ""))
    node = BNode()
    g.add((subject, DYN[prop], node))
    g.add((node, RDF.type, QUDT.QuantityValue))
    g.add((node, QUDT.numericValue, Literal(1.0, datatype=XSD.double)))
    g.add((node, QUDT.unit, unit))
    g.add((node, QUDT.hasQuantityKind, kind))
    if source is not None:
        g.add((node, DCT.source, source))
    if activity is not None:
        g.add((node, PROV.wasGeneratedBy, activity))
    return node


def _test_graph(subject=_TEST, *, skip: tuple[str, ...] = ()) -> Graph:
    """An SHPB test with every pulse value stamped, apart from *skip*."""
    g = Graph()
    g.add((subject, RDF.type, DYN.SHPBCompression))
    for prop in _PULSE:
        if prop not in skip:
            _qv(g, subject, prop, activity=subject)
    return g


def _stamp_issues(ontology_manager, graph: Graph) -> list[ValidationIssue]:
    """Run the save gate; keep only the computed-stamp results."""
    from dynamat.gui.parsers import rdf_core

    result = rdf_core.validate_graph(graph, ontology_manager)
    return [
        i for i in result.get_all_issues()
        if _OUTER_SUFFIX in i.message
        or i.message.startswith((_NO_ACTIVITY, _NO_SOURCE))
    ]


def _outer(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    return [i for i in issues if _OUTER_SUFFIX in i.message]


def _details(issues: list[ValidationIssue], node) -> set[str]:
    """Stamp predicates reported missing on QV *node*."""
    return {i.result_path for i in issues if i.focus_node == str(node)}


class TestStampedTest:

    def test_all_seven_stamped_report_nothing(self, ontology_manager):
        assert _stamp_issues(ontology_manager, _test_graph()) == []

    def test_placeholder_activity_passes(self, ontology_manager):
        """The equipment page graph names dyn:_val_equipment before rename."""
        placeholder = DYN._val_equipment
        assert _stamp_issues(ontology_manager, _test_graph(placeholder)) == []


class TestMissingStamp:

    @pytest.mark.parametrize("prop", sorted(_PULSE))
    def test_unstamped_value_named_once(self, ontology_manager, prop):
        g = _test_graph(skip=(prop,))
        node = _qv(g, _TEST, prop, source=None, activity=None)
        issues = _stamp_issues(ontology_manager, g)

        outer = _outer(issues)
        assert len(outer) == 1
        hit = outer[0]
        assert hit.focus_node == str(_TEST)
        assert hit.result_path == str(DYN[prop])
        assert hit.severity == ValidationSeverity.VIOLATION
        assert hit.message.startswith(_PULSE[prop][2])
        assert "Re-export the test" in hit.message
        # The per-predicate details, on the QV node.
        assert _details(issues, node) == {
            str(PROV.wasGeneratedBy), str(DCT.source),
        }

    @pytest.mark.parametrize("prop", _WARNING_PRESENCE)
    def test_stamp_blocks_even_where_presence_only_warns(self, ontology_manager, prop):
        from dynamat.gui.parsers import rdf_core

        g = _test_graph(skip=(prop,))
        _qv(g, _TEST, prop, source=None, activity=None)
        result = rdf_core.validate_graph(g, ontology_manager)
        assert any(
            _OUTER_SUFFIX in i.message and i.result_path == str(DYN[prop])
            for i in result.violations
        )
        assert not any(_OUTER_SUFFIX in i.message for i in result.warnings)

    def test_source_without_activity(self, ontology_manager):
        g = _test_graph(skip=("hasPulseSpeed",))
        node = _qv(g, _TEST, "hasPulseSpeed", activity=None)
        issues = _stamp_issues(ontology_manager, g)
        assert [i.result_path for i in _outer(issues)] == [str(DYN.hasPulseSpeed)]
        assert _details(issues, node) == {str(PROV.wasGeneratedBy)}
        detail = next(i for i in issues if i.focus_node == str(node))
        assert detail.message.startswith(_NO_ACTIVITY)

    def test_activity_without_source(self, ontology_manager):
        g = _test_graph(skip=("hasPulseRiseTime",))
        node = _qv(g, _TEST, "hasPulseRiseTime", source=None, activity=_TEST)
        issues = _stamp_issues(ontology_manager, g)
        assert [i.result_path for i in _outer(issues)] == [str(DYN.hasPulseRiseTime)]
        assert _details(issues, node) == {str(DCT.source)}

    @pytest.mark.parametrize("source", [
        Literal("User", datatype=XSD.string),
        Literal("Computed"),  # plain literal: not the typed sh:hasValue
    ], ids=["other_source", "untyped_computed"])
    def test_wrong_source_fails(self, ontology_manager, source):
        g = _test_graph(skip=("hasPulseLength",))
        node = _qv(g, _TEST, "hasPulseLength", source=source, activity=_TEST)
        assert _details(_stamp_issues(ontology_manager, g), node) == {str(DCT.source)}

    def test_literal_activity_fails(self, ontology_manager):
        g = _test_graph(skip=("hasPulseDuration",))
        node = _qv(g, _TEST, "hasPulseDuration",
                   activity=Literal(str(_TEST), datatype=XSD.string))
        assert _details(_stamp_issues(ontology_manager, g), node) == {
            str(PROV.wasGeneratedBy),
        }

    def test_two_activities_fail(self, ontology_manager):
        g = _test_graph(skip=("hasPulseDuration",))
        node = _qv(g, _TEST, "hasPulseDuration", activity=_TEST)
        g.add((node, PROV.wasGeneratedBy, DYN.Other_SHPBTest))
        assert _details(_stamp_issues(ontology_manager, g), node) == {
            str(PROV.wasGeneratedBy),
        }


class TestScope:

    @pytest.mark.parametrize("prop", ["hasPulseSpeed", "hasMeasuredWaveSpeed", "hasPulseRiseTime"])
    def test_absent_value_is_not_required(self, ontology_manager, prop):
        """143 of 159 stored tests carry hasPulseSpeed, none hasMeasuredWaveSpeed."""
        assert _stamp_issues(ontology_manager, _test_graph(skip=(prop,))) == []

    def test_typed_input_value_untouched(self, ontology_manager):
        """The gate's dyn:hasStrikerVelocity is operator input: no stamp, no result."""
        g = _test_graph()
        _qv(g, _TEST, "hasStrikerVelocity", source=None, activity=None)
        assert _stamp_issues(ontology_manager, g) == []

    def test_untargeted_shape_ignores_loose_qv(self, ontology_manager):
        """A QuantityValue not reached through a pulse path is not checked."""
        g = Graph()
        g.add((DYN.Spec_1, RDF.type, DYN.Specimen))
        _qv(g, DYN.Spec_1, "hasOriginalLength", source=None, activity=None)
        assert _stamp_issues(ontology_manager, g) == []


class TestStrikerVelocityPair:
    """The gate's reading, and the velocity the incident pulse gives."""

    _READING, _RESULT = "At most one striker velocity reading", "At most one striker velocity from the incident pulse"
    _UNSTAMPED = "A determined striker velocity is the analysis's"

    def _messages(self, ontology_manager, *values) -> set[str]:
        """Messages on a test's striker velocities, each a (role, stamped) pair."""
        from dynamat.gui.parsers import rdf_core

        g = _test_graph()
        for role, stamped in values:
            node = _qv(g, _TEST, "hasStrikerVelocity", source=_COMPUTED if stamped else None,
                       activity=_TEST if stamped else None)
            if role is not None:
                g.add((node, RDF.type, DYN[role]))
        issues = rdf_core.validate_graph(g, ontology_manager).get_all_issues()
        return {i.message for i in issues if "triker velocity" in i.message}

    @pytest.mark.parametrize("values", [
        [("MeasuredValue", False)],
        [(None, False)],                                                # written before roles
        [("DeterminedValue", True)],
        [("MeasuredValue", False), ("DeterminedValue", True)],
    ])
    def test_accepted(self, ontology_manager, values):
        found = self._messages(ontology_manager, *values)
        assert not any(m.startswith((self._READING, self._RESULT, self._UNSTAMPED)) for m in found), found

    @pytest.mark.parametrize("values, message", [
        ([("MeasuredValue", False)] * 2, _READING),
        ([("DeterminedValue", True)] * 2, _RESULT),
        ([("MeasuredValue", False), ("DeterminedValue", False)], _UNSTAMPED),
    ])
    def test_refused(self, ontology_manager, values, message):
        assert any(m.startswith(message) for m in self._messages(ontology_manager, *values))
