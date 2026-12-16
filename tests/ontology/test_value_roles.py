"""Tests for dynamat.ontology.value_roles and the role annotations it reads.

A stored value is typed with its role (``dyn:SpecifiedValue`` /
``dyn:MeasuredValue`` / ``dyn:DeterminedValue``); a measurement property
names the role of an entered value (``dyn:hasValueRole``) and the roles
it can hold in read order (``dyn:hasValueRoleOrder``).

Validates that:
- The vocabulary round-trips: role word <-> class, and an unknown word
  is refused.
- A node's role is its role class; a value written before roles takes
  the role its ``dc:source`` fixes ("Computed" / "Consensus":
  determined), else the property's entry role.
- The read order is the annotated list, else the entry role alone, and
  ranks a role outside it last.
- The write rule: a source word that fixes the role ("Computed" /
  "Consensus": determined) wins, then an explicit role, then the entry
  role; a corridor is specified when the property allows it.
- The shipped ontology: every property whose range is a QuantityValue
  or a corridor (unions included) carries exactly one entry role, inside
  its read order; the rulings of 2026-12-10 hold (striker velocity read
  Determined first; the rig distances Measured).
- The role classes are declared and pairwise disjoint; the PMDco / IAO /
  EMMO alignment file parses, maps each role class, and is not loaded
  into the platform's ontology graph.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, SKOS

import dynamat.ontology as ontology_pkg
from dynamat.ontology.value_roles import (
    DETERMINED,
    MEASURED,
    ROLE_CLASSES,
    ROLES,
    SPECIFIED,
    entry_role,
    is_own_determination,
    literature_role,
    role_class,
    role_of_node,
    role_order,
    role_rank,
    stored_role,
    write_role,
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
DC = Namespace("http://purl.org/dc/terms/")
QUDT = Namespace("http://qudt.org/schema/qudt/")
PROV = Namespace("http://www.w3.org/ns/prov#")

_ALIGNMENT = Path(ontology_pkg.__file__).parent / "alignment" / "value_roles_alignment.ttl"

_TBOX = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
dyn:hasOne a owl:ObjectProperty ; dyn:hasValueRole dyn:MeasuredValue .
dyn:hasMany a owl:ObjectProperty ; dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasValueRoleOrder ( dyn:DeterminedValue dyn:MeasuredValue dyn:SpecifiedValue ) .
dyn:hasSize a owl:ObjectProperty ; dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasLiteratureValueRole dyn:SpecifiedValue ;
    dyn:hasValueRoleOrder ( dyn:MeasuredValue dyn:SpecifiedValue ) .
dyn:hasFit a owl:ObjectProperty ; dyn:hasValueRole dyn:DeterminedValue ;
    dyn:hasValueRoleOrder ( dyn:DeterminedValue dyn:SpecifiedValue ) .
dyn:hasRange a owl:ObjectProperty ; dyn:hasValueRole dyn:DeterminedValue .
dyn:hasNone a owl:ObjectProperty .
"""


@pytest.fixture(scope="module")
def tbox() -> Graph:
    g = Graph()
    g.parse(data=_TBOX, format="turtle")
    return g


def _node(g: Graph, *, role_cls=None, source=None) -> BNode:
    node = BNode()
    g.add((node, RDF.type, QUDT.QuantityValue))
    if role_cls is not None:
        g.add((node, RDF.type, role_cls))
    if source is not None:
        g.add((node, DC.source, Literal(source)))
    return node


class TestVocabulary:

    def test_role_words_map_to_classes(self):
        assert ROLES == (SPECIFIED, MEASURED, DETERMINED)
        assert [role_class(r) for r in ROLES] == [
            DYN.SpecifiedValue, DYN.MeasuredValue, DYN.DeterminedValue]

    def test_unknown_role_is_refused(self):
        with pytest.raises(ValueError, match="Unknown value role 'Derived'"):
            role_class("Derived")


class TestStoredRole:

    def test_typed_node(self):
        g = Graph()
        assert role_of_node(g, _node(g, role_cls=DYN.DeterminedValue)) == DETERMINED

    def test_untyped_node_has_no_role(self):
        g = Graph()
        assert role_of_node(g, _node(g)) is None

    def test_type_wins_over_source(self):
        g = Graph()
        node = _node(g, role_cls=DYN.MeasuredValue, source="Computed")
        assert stored_role(g, node, SPECIFIED) == MEASURED

    @pytest.mark.parametrize("source", ["Computed", "Consensus"])
    def test_legacy_source_that_fixes_the_role(self, source):
        g = Graph()
        assert stored_role(g, _node(g, source=source), MEASURED) == DETERMINED

    @pytest.mark.parametrize("source", ["User", "Literature", "Experimental", None])
    def test_legacy_value_takes_the_entry_role(self, source):
        g = Graph()
        assert stored_role(g, _node(g, source=source), MEASURED) == MEASURED


class TestOrder:

    def test_entry_role(self, tbox):
        assert entry_role(tbox, DYN.hasOne) == MEASURED
        assert entry_role(tbox, "dyn:hasFit") == DETERMINED
        assert entry_role(tbox, str(DYN.hasNone)) is None

    def test_annotated_order(self, tbox):
        assert role_order(tbox, DYN.hasMany) == (DETERMINED, MEASURED, SPECIFIED)

    def test_single_role_property(self, tbox):
        assert role_order(tbox, DYN.hasOne) == (MEASURED,)

    def test_unannotated_property(self, tbox):
        assert role_order(tbox, DYN.hasNone) == ()

    def test_rank(self):
        order = (DETERMINED, MEASURED, SPECIFIED)
        assert [role_rank(r, order) for r in (DETERMINED, MEASURED, SPECIFIED, None)] == [0, 1, 2, 3]
        assert role_rank(SPECIFIED, (MEASURED,)) == 1


class TestWriteRole:

    def test_explicit_role_wins_over_the_entry_role(self, tbox):
        assert write_role({'role': SPECIFIED, 'source': "User"}, tbox, DYN.hasMany) == SPECIFIED

    @pytest.mark.parametrize("source", ["Computed", "Consensus"])
    def test_source_that_fixes_the_role_wins_over_an_explicit_one(self, tbox, source):
        """A widget's role from a loaded value outlives the engine's refill."""
        assert write_role({'role': MEASURED, 'source': source}, tbox, DYN.hasMany) == DETERMINED

    def test_explicit_role_is_validated(self, tbox):
        with pytest.raises(ValueError):
            write_role({'role': "Set"}, tbox, DYN.hasMany)
        with pytest.raises(ValueError):
            write_role({'role': "Set", 'source': "Computed"}, tbox, DYN.hasMany)

    @pytest.mark.parametrize("source", ["Computed", "Consensus"])
    def test_source_that_fixes_the_role(self, tbox, source):
        assert write_role({'source': source}, tbox, DYN.hasOne) == DETERMINED

    def test_entry_role_otherwise(self, tbox):
        assert write_role({'source': "User"}, tbox, DYN.hasMany) == MEASURED
        assert write_role({}, tbox, DYN.hasOne) == MEASURED

    def test_literature_size_is_nominal(self, tbox):
        """No document measured the lab's own bar: its catalogue size is Specified."""
        assert literature_role(tbox, DYN.hasSize) == SPECIFIED
        assert write_role({'source': "Literature"}, tbox, DYN.hasSize) == SPECIFIED
        for source in ("User", "Experimental", None):
            assert write_role({'source': source}, tbox, DYN.hasSize) == MEASURED
        assert write_role({'source': "Literature", 'role': MEASURED}, tbox, DYN.hasSize) == MEASURED

    def test_literature_value_takes_the_entry_role_elsewhere(self, tbox):
        assert literature_role(tbox, DYN.hasMany) is None
        assert write_role({'source': "Literature"}, tbox, DYN.hasMany) == MEASURED

    def test_nothing_decides(self, tbox):
        assert write_role({}, tbox, DYN.hasNone) is None
        assert write_role({}, None, DYN.hasOne) is None
        assert write_role({}, tbox, None) is None

    def test_corridor_is_specified_where_allowed(self, tbox):
        assert write_role({}, tbox, DYN.hasFit, corridor=True) == SPECIFIED
        assert write_role({}, tbox, DYN.hasRange, corridor=True) == DETERMINED


class TestIsOwnDetermination:
    """A record's result for a quantity it also reads: no form or rule input."""

    @pytest.mark.parametrize("prop, role_cls, activity, own", [
        ("hasMany", DYN.DeterminedValue, DYN.T1, True),
        ("hasMany", DYN.MeasuredValue, DYN.T1, False),       # the reading
        ("hasMany", DYN.DeterminedValue, DYN.T2, False),     # another record's result
        ("hasMany", DYN.DeterminedValue, None, False),       # a result nobody claims
        ("hasFit", DYN.DeterminedValue, DYN.T1, False),      # a derived field of the form
    ])
    def test_rule(self, tbox, prop, role_cls, activity, own):
        g = Graph()
        node = _node(g, role_cls=role_cls)
        if activity is not None:
            g.add((node, PROV.wasGeneratedBy, activity))
        assert is_own_determination(g, DYN.T1, node, DYN[prop], tbox) is own

    def test_a_plain_number_is_a_reading(self, tbox):
        assert is_own_determination(Graph(), DYN.T1, Literal(20.0), DYN.hasMany, tbox) is False


def _measurement_properties(g: Graph) -> set[URIRef]:
    """Properties whose range (or a member of a union range) is a QV or a corridor."""
    targets = {QUDT.QuantityValue, DYN.BoundsQuantityValue}
    found = set()
    for prop, rng in g.subject_objects(RDFS.range):
        members = {rng}
        for union in g.objects(rng, OWL.unionOf):
            members |= set(Collection(g, union))
        if members & targets and isinstance(prop, URIRef):
            found.add(prop)
    return found


class TestShippedOntology:

    def test_every_measurement_property_has_one_entry_role(self, ontology_manager):
        g = ontology_manager.graph
        props = _measurement_properties(g)
        assert len(props) > 100
        wrong = sorted(str(p) for p in props
                       if len(list(g.objects(p, DYN.hasValueRole))) != 1
                       or entry_role(g, p) is None)
        assert wrong == []

    def test_only_measurement_properties_carry_roles(self, ontology_manager):
        g = ontology_manager.graph
        annotated = set(g.subjects(DYN.hasValueRole, None))
        assert annotated - _measurement_properties(g) == set()

    def test_entry_role_is_in_the_read_order(self, ontology_manager):
        g = ontology_manager.graph
        outside = sorted(str(p) for p in g.subjects(DYN.hasValueRole, None)
                         if entry_role(g, p) not in role_order(g, p))
        assert outside == []

    def test_literature_role_is_another_role_the_property_holds(self, ontology_manager):
        g = ontology_manager.graph
        annotated = set(g.subjects(DYN.hasLiteratureValueRole, None))
        assert annotated == {DYN.hasOriginalDiameter, DYN.hasOriginalLength, DYN.hasThickness}
        for prop in annotated:
            assert literature_role(g, prop) == SPECIFIED
            assert entry_role(g, prop) == MEASURED
            assert SPECIFIED in role_order(g, prop)

    def test_handbook_density_stays_measured(self, ontology_manager):
        assert write_role({'source': "Literature"}, ontology_manager.graph, DYN.hasDensity) == MEASURED

    def test_striker_velocity_reads_the_pulse_first(self, ontology_manager):
        g = ontology_manager.graph
        assert entry_role(g, DYN.hasStrikerVelocity) == MEASURED
        assert role_order(g, DYN.hasStrikerVelocity) == (DETERMINED, MEASURED, SPECIFIED)

    @pytest.mark.parametrize("prop", [
        "hasBarrelOffset", "hasMomentumTrapTailoredDistance", "hasStopperDistance",
        "hasLaserGateDistance"])
    def test_rig_distances_are_measured(self, ontology_manager, prop):
        assert role_order(ontology_manager.graph, DYN[prop]) == (MEASURED,)

    def test_role_classes_are_disjoint(self, ontology_manager):
        g = ontology_manager.graph
        for cls in ROLE_CLASSES.values():
            assert (cls, RDF.type, OWL.Class) in g
        member_sets = [set(Collection(g, m)) for d in g.subjects(RDF.type, OWL.AllDisjointClasses)
                       for m in g.objects(d, OWL.members)]
        assert set(ROLE_CLASSES.values()) in member_sets


class TestAlignment:

    def test_alignment_maps_every_role(self):
        g = Graph()
        g.parse(_ALIGNMENT, format="turtle")
        assert set(g.objects(DYN.SpecifiedValue, SKOS.closeMatch)) >= {
            URIRef("https://w3id.org/pmd/co/PMD_0060009")}
        assert set(g.objects(DYN.MeasuredValue, SKOS.closeMatch)) >= {
            URIRef("http://purl.obolibrary.org/obo/IAO_0000109")}
        assert set(g.objects(DYN.DeterminedValue, SKOS.closeMatch)) >= {
            URIRef("https://w3id.org/pmd/co/PMD_0025035")}

    def test_alignment_is_not_loaded(self, ontology_manager):
        assert next(ontology_manager.graph.triples((None, SKOS.closeMatch, None)), None) is None
