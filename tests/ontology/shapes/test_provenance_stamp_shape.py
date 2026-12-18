"""SHACL tests for the provenance stamp and operator rules (review finding H8).

Pins the two record-wide rules in ``core_shapes.ttl``:

- ``dyn:ProvenanceStampShape`` caps ``dyn:hasCreatedBy`` (a
  ``dyn:User``), ``dyn:hasCreatedDate`` and ``dyn:hasAppVersion`` at one
  value, and ``dyn:ProvenanceStampRequiredShape`` requires each of them,
  on every ``dyn:Entity`` (activities included, since 2026-12-16
  ``dyn:BoundsDerivationActivity`` too) and on the calibration cards
  outside that tree (parameter cards and their ensemble subclasses,
  bounds cards). Each missing stamp gets its own
  message and path. ``dyn:User``, ``dyn:Laboratory``, ``dyn:DataSeries``
  (and subclasses), ``dyn:SHPBSimulationResult`` and blank nodes are
  exempt from the presence rule (the required shape's SPARQL target
  never selects them); ``dyn:GaugeCalibrationCertificate`` and
  ``dyn:AnalysisFile`` are out of scope.
- ``dyn:ActivityShape`` requires at least one ``dyn:hasUser`` on every
  activity, ``dyn:BoundsDerivationActivity`` included by inheritance.

Validation runs the production engine: the session ontology through
:func:`~dynamat.ontology.input_contract.get_cached_contract`,
:func:`~dynamat.ontology.input_contract.augment_with_external_types`
and ``validate_graph(merge_ontology=False)``, scoped to the subjects
each test writes, exactly as the GUI save gate does. The creator
``dyn:User_Test`` is typed ``dyn:User`` by the ``catalog_test_users``
fixture (no ``dyn:User`` ships in ``class_individuals/``).
"""

from __future__ import annotations

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

DYN = Namespace("https://dynamat.utep.edu/ontology#")

pytestmark = pytest.mark.usefixtures("catalog_test_users")

_CREATOR = DYN.User_Test
# Message prefixes of the four presence rules (the full text is the
# user-facing message in the save dialog).
_MISSING = {
    "hasCreatedBy": "Created By is missing",
    "hasCreatedDate": "Created Date is missing",
    "hasAppVersion": "App Version is missing",
}
_OPERATOR_MISSING = "Operator is missing"


def _issues(ontology_manager, graph: Graph) -> list:
    """Validate *graph* through the save-gate engine; return the violations."""
    from dynamat.ontology.input_contract import (
        augment_with_external_types,
        get_cached_contract,
    )

    contract = get_cached_contract(ontology_manager)
    scope = {str(s) for s in graph.subjects()}
    report = contract.validate_graph(
        augment_with_external_types(graph, contract.ontology_graph),
        merge_ontology=False,
        scope_subjects=scope,
    )
    return report.errors


def _stamp_messages(issues, focus) -> set[str]:
    """Stamp / operator prefixes reported on *focus*."""
    prefixes = set(_MISSING.values()) | {_OPERATOR_MISSING}
    return {
        p for i in issues if i.focus_node == str(focus)
        for p in prefixes if i.message.startswith(p)
    }


def _stamp(g: Graph, node, *, skip: str | None = None) -> None:
    """Add the three creation stamps to *node*, leaving out *skip*."""
    if skip != "hasCreatedBy":
        g.add((node, DYN.hasCreatedBy, _CREATOR))
    if skip != "hasCreatedDate":
        g.add((node, DYN.hasCreatedDate,
               Literal("2026-09-30T10:00:00", datatype=XSD.dateTime)))
    if skip != "hasAppVersion":
        g.add((node, DYN.hasAppVersion, Literal("0.1.0", datatype=XSD.string)))


def _record(cls_local: str, local: str = "Rec_1") -> tuple[Graph, URIRef]:
    g = Graph()
    node = DYN[local]
    g.add((node, RDF.type, DYN[cls_local]))
    return g, node


# Stamp scope: one class per record family, with the depth of the
# dyn:Entity ancestor where it has one (the input contract's transitive
# rdf:type closure is what makes depth irrelevant).
_STAMP_SCOPE = [
    "Specimen",                    # Specimen -> PhysicalObject -> Entity (depth 2)
    "SHPBCompression",             # -> DynamicTest -> MechanicalTest -> LaboratoryActivity -> Activity -> Entity (depth 5)
    "MonolithicManufacturingInstance",
    "SpecimenBatchID",
    "JCParameterCard",             # outside dyn:Entity: explicit target
    "ZAParameterCard",
    "EnsembleParameterCard",       # reached through its JCParameterCard parent
    "ZAEnsembleParameterCard",
    "JCParameterBounds",           # bounds cards: owner ruling 2026-09-30
    "ZAParameterBounds",
    "BoundsDerivationActivity",    # -> ComputationalActivity -> Activity -> Entity (depth 3)
]

_ACTIVITIES = [
    "SHPBCompression",
    "JCCalibrationActivity",
    "ZACalibrationActivity",
    "EnsembleCalibrationActivity",
    "ZAEnsembleCalibrationActivity",
    "ModelGenerationActivity",
    "SHPBSimulationActivity",
    "BoundsDerivationActivity",
]


class TestStampsRequired:

    @pytest.mark.parametrize("cls_local", _STAMP_SCOPE)
    def test_bare_record_reports_all_three_stamps(self, ontology_manager, cls_local):
        g, node = _record(cls_local)
        found = _stamp_messages(_issues(ontology_manager, g), node)
        assert set(_MISSING.values()) <= found

    @pytest.mark.parametrize("cls_local", _STAMP_SCOPE)
    def test_stamped_record_reports_none(self, ontology_manager, cls_local):
        g, node = _record(cls_local)
        _stamp(g, node)
        g.add((node, DYN.hasUser, _CREATOR))  # activities also need an operator
        assert _stamp_messages(_issues(ontology_manager, g), node) == set()

    @pytest.mark.parametrize("cls_local", ["Specimen", "JCParameterCard", "ZAParameterBounds"])
    @pytest.mark.parametrize("missing", sorted(_MISSING))
    def test_each_missing_stamp_named(self, ontology_manager, cls_local, missing):
        g, node = _record(cls_local)
        _stamp(g, node, skip=missing)
        issues = _issues(ontology_manager, g)
        assert _stamp_messages(issues, node) == {_MISSING[missing]}
        hit = next(i for i in issues if i.message.startswith(_MISSING[missing]))
        assert hit.path == str(DYN[missing])

    def test_creator_message_tells_user_what_to_do(self, ontology_manager):
        g, node = _record("Specimen")
        hit = next(
            i for i in _issues(ontology_manager, g)
            if i.message.startswith(_MISSING["hasCreatedBy"])
        )
        assert "Select a user in the action panel" in hit.message


class TestStampCaps:

    def test_two_creators_violate(self, ontology_manager):
        g, node = _record("Specimen")
        _stamp(g, node)
        g.add((node, DYN.hasCreatedBy, DYN.User_ErwinCazares))
        issues = _issues(ontology_manager, g)
        assert any(
            i.focus_node == str(node) and i.path == str(DYN.hasCreatedBy)
            for i in issues
        )

    def test_creator_must_be_user(self, ontology_manager):
        g, node = _record("JCParameterCard")
        _stamp(g, node, skip="hasCreatedBy")
        g.add((node, DYN.hasCreatedBy, DYN.SS316))  # a Material, not a dyn:User
        issues = _issues(ontology_manager, g)
        assert any(
            i.focus_node == str(node) and i.path == str(DYN.hasCreatedBy)
            and not i.message.startswith(_MISSING["hasCreatedBy"])
            for i in issues
        )

    def test_caps_apply_to_exempt_records(self, ontology_manager):
        # Exemption lifts the presence rule only.
        g, node = _record("User", "User_Capped")
        g.add((node, DYN.hasAppVersion, Literal("0.1.0", datatype=XSD.string)))
        g.add((node, DYN.hasAppVersion, Literal("0.2.0", datatype=XSD.string)))
        issues = _issues(ontology_manager, g)
        assert any(
            i.focus_node == str(node) and i.path == str(DYN.hasAppVersion)
            for i in issues
        )


class TestExemptions:

    @pytest.mark.parametrize("cls_local", [
        "User", "Laboratory", "DataSeries", "RawSignal", "ProcessedData",
        "SHPBSimulationResult",
    ])
    def test_exempt_class_needs_no_stamps(self, ontology_manager, cls_local):
        g, node = _record(cls_local)
        assert _stamp_messages(_issues(ontology_manager, g), node) == set()

    def test_blank_node_needs_no_stamps(self, ontology_manager):
        g = Graph()
        node = BNode()
        g.add((node, RDF.type, DYN.Specimen))
        assert _stamp_messages(_issues(ontology_manager, g), node) == set()

    @pytest.mark.parametrize("cls_local", ["GaugeCalibrationCertificate", "AnalysisFile", "ModelGenArtifact"])
    def test_out_of_scope_class_needs_no_stamps(self, ontology_manager, cls_local):
        g, node = _record(cls_local)
        assert _stamp_messages(_issues(ontology_manager, g), node) == set()


class TestOperatorRequired:

    @pytest.mark.parametrize("cls_local", _ACTIVITIES)
    def test_activity_without_user_violates(self, ontology_manager, cls_local):
        g, node = _record(cls_local)
        _stamp(g, node)
        assert _OPERATOR_MISSING in _stamp_messages(_issues(ontology_manager, g), node)

    @pytest.mark.parametrize("cls_local", _ACTIVITIES)
    def test_activity_with_user_passes(self, ontology_manager, cls_local):
        g, node = _record(cls_local)
        _stamp(g, node)
        g.add((node, DYN.hasUser, _CREATOR))
        assert _OPERATOR_MISSING not in _stamp_messages(_issues(ontology_manager, g), node)

    def test_several_users_allowed(self, ontology_manager):
        g, node = _record("SHPBCompression")
        _stamp(g, node)
        g.add((node, DYN.hasUser, _CREATOR))
        g.add((node, DYN.hasUser, DYN.User_ErwinCazares))
        issues = _issues(ontology_manager, g)
        assert not any(
            i.focus_node == str(node) and i.path == str(DYN.hasUser) for i in issues
        )

    def test_has_operator_no_longer_names_the_operator(self, ontology_manager):
        # dyn:hasOperator does not satisfy the operator rule any more.
        g, node = _record("SHPBSimulationActivity")
        _stamp(g, node)
        g.add((node, DYN.hasOperator, _CREATOR))
        assert _OPERATOR_MISSING in _stamp_messages(_issues(ontology_manager, g), node)


class TestCriterionOperatorString:

    def test_comparison_string_on_criterion_node_validates(self, ontology_manager):
        """``dyn:hasOperator`` keeps its comparison-operator meaning.

        A calibration activity whose ``dyn:CalibrationConfig`` carries a
        ``dyn:hasMeasurementCriterion`` node with ``dyn:hasOperator ">="``
        reports nothing about that predicate.
        """
        g, node = _record("JCCalibrationActivity")
        _stamp(g, node)
        g.add((node, DYN.hasUser, _CREATOR))
        cfg, crit = BNode(), BNode()
        g.add((cfg, RDF.type, DYN.CalibrationConfig))
        g.add((node, DYN.hasCalibrationConfig, cfg))
        g.add((cfg, DYN.hasMeasurementCriterion, crit))
        g.add((crit, DYN.hasMetric, DYN.Metric_FBC_Plateau))
        g.add((crit, DYN.hasOperator, Literal(">=")))
        g.add((crit, DYN.hasThreshold, Literal(0.8, datatype=XSD.double)))
        issues = _issues(ontology_manager, g)
        assert not any(i.path == str(DYN.hasOperator) for i in issues)
        assert _stamp_messages(issues, crit) == set()
