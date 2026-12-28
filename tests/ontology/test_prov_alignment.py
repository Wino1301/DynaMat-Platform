"""The DynaMat classes and links against W3C PROV-O.

PROV-O declares ``prov:Activity`` and ``prov:Entity`` disjoint.  Until
2026-12-16 ``dyn:Activity`` was a subclass of both, so a reasoner found
every stored activity inconsistent.  Pinned here, on the ontology the
platform loads:

- no ``dyn:`` class reaches both sides, and each direct subclass of the
  general root ``dyn:Entity`` states one;
- a ``dyn:`` property that specialises a PROV one has a domain and a range
  that fit it, so stating the link never infers the wrong side;
- an activity is either a laboratory or a computational one;
- the form of what a computation records about its code
  (``dyn:ComputationalActivityShape``), and that none of it is required.

PROV-O is not loaded by the platform, so the domains and ranges used are
copied below (https://www.w3.org/ns/prov-o, 2013-04-30).
"""

from __future__ import annotations

import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, PROV, RDF, RDFS, XSD

DYN = Namespace("https://dynamat.utep.edu/ontology#")
DCTERMS = Namespace("http://purl.org/dc/terms/")

# PROV-O superclasses of the PROV classes our ontology names.
_PROV_SUPERCLASSES = {
    PROV.Collection: PROV.Entity,
    PROV.SoftwareAgent: PROV.Agent,
}
# Domain and range in PROV-O of the PROV properties our ontology specialises.
_PROV_SIGNATURES = {
    PROV.used: (PROV.Activity, PROV.Entity),
    PROV.wasAssociatedWith: (PROV.Activity, PROV.Agent),
    PROV.wasDerivedFrom: (PROV.Entity, PROV.Entity),
}
_SIDES = {PROV.Activity, PROV.Entity, PROV.Agent}
_COMMIT = "58d4c6e8" + "0" * 32


def _sides(graph: Graph, cls) -> set:
    """PROV sides (activity / entity / agent) *cls* is a subclass of."""
    ancestors = set(graph.transitive_objects(cls, RDFS.subClassOf))
    ancestors |= {_PROV_SUPERCLASSES[a] for a in ancestors & set(_PROV_SUPERCLASSES)}
    return ancestors & _SIDES


def _members(graph: Graph, node) -> list:
    """The classes of a domain or range: itself, or its ``owl:unionOf`` members."""
    union = graph.value(node, OWL.unionOf)
    return list(Collection(graph, union)) if union is not None else [node]


def _dyn_classes(graph: Graph) -> set:
    return {c for c in graph.subjects(RDF.type, OWL.Class)
            if isinstance(c, URIRef) and str(c).startswith(str(DYN))}


def _prov_specialisations(graph: Graph) -> dict:
    """``dyn:`` property -> the PROV property it specialises, at any depth."""
    return {
        prop: parent
        for prop in set(graph.subjects(RDFS.subPropertyOf, None))
        for parent in graph.transitive_objects(prop, RDFS.subPropertyOf)
        if str(parent).startswith(str(PROV)) and str(prop).startswith(str(DYN))
    }


@pytest.fixture(scope="module")
def graph(ontology_manager) -> Graph:
    return ontology_manager.graph


class TestActivityEntityDisjointness:

    def test_no_class_is_both_activity_and_entity(self, graph):
        both = {str(c) for c in _dyn_classes(graph)
                if {PROV.Activity, PROV.Entity} <= _sides(graph, c)}
        assert both == set()

    def test_the_general_root_takes_no_side(self, graph):
        assert _sides(graph, DYN.Entity) == set()

    def test_every_direct_subclass_of_the_root_takes_one(self, graph):
        children = set(graph.subjects(RDFS.subClassOf, DYN.Entity))
        assert len(children) > 20  # the query found the real tree
        assert {str(c) for c in children if not _sides(graph, c)} == set()

    @pytest.mark.parametrize("cls", [
        "AnalysisFile", "ProcessedDataFile", "RawDataFile", "ModelGenArtifact",
        "JCParameterCard", "ZAEnsembleParameterCard", "JCParameterBounds", "ZAParameterBounds",
        "GaugeCalibrationCertificate", "AlignmentParams", "Specimen", "SpecimenBatchID", "DataSeries",
    ])
    def test_what_activities_use_and_make_is_an_entity(self, graph, cls):
        assert _sides(graph, DYN[cls]) == {PROV.Entity}

    def test_files_stay_out_of_the_stamped_tree(self, graph):
        """A file's provenance is its run's: under ``dyn:Entity`` the gate would demand stamps on it."""
        assert DYN.Entity not in set(graph.transitive_objects(DYN.AnalysisFile, RDFS.subClassOf))


class TestActivityKinds:

    def test_every_activity_class_is_one_kind(self, graph):
        kinds = {DYN.LaboratoryActivity, DYN.ComputationalActivity}
        classes = set(graph.transitive_subjects(RDFS.subClassOf, DYN.Activity)) - {DYN.Activity}
        wrong = {str(c): len(kinds & set(graph.transitive_objects(c, RDFS.subClassOf)))
                 for c in classes
                 if len(kinds & set(graph.transitive_objects(c, RDFS.subClassOf))) != 1}
        assert wrong == {}

    @pytest.mark.parametrize("cls, kind", [
        ("SHPBCompression", "LaboratoryActivity"),
        ("SEMTest", "LaboratoryActivity"),
        ("SHPBAnalysisActivity", "ComputationalActivity"),
        ("ShiftSearchActivity", "ComputationalActivity"),
        ("ConsensusActivity", "ComputationalActivity"),
        ("ZAEnsembleCalibrationActivity", "ComputationalActivity"),
        ("BoundsDerivationActivity", "ComputationalActivity"),
        ("SHPBSimulationActivity", "ComputationalActivity"),
        ("ModelGenerationActivity", "ComputationalActivity"),
    ])
    def test_kind(self, graph, cls, kind):
        assert DYN[kind] in set(graph.transitive_objects(DYN[cls], RDFS.subClassOf))

    def test_the_kinds_are_declared_disjoint(self, graph):
        assert (DYN.LaboratoryActivity, OWL.disjointWith, DYN.ComputationalActivity) in graph


class TestPropertyMappings:

    def test_domains_and_ranges_fit_the_prov_property(self, graph):
        wrong = []
        for prop, parent in _prov_specialisations(graph).items():
            domain, range_ = _PROV_SIGNATURES[parent]
            for predicate, side in ((RDFS.domain, domain), (RDFS.range, range_)):
                classes = [c for n in graph.objects(prop, predicate) for c in _members(graph, n)]
                assert classes, f"{prop} has no {predicate}"
                wrong += [(str(prop), str(c)) for c in classes if side not in _sides(graph, c)]
        assert wrong == []

    @pytest.mark.parametrize("prop, parent", [
        ("performedOn", PROV.used),
        ("hasIncidentBar", PROV.used),
        ("hasPulseShaper", PROV.used),
        ("usedJCBounds", PROV.used),
        ("derivedFrom", PROV.wasDerivedFrom),
        ("hasUser", PROV.wasAssociatedWith),
        ("hasSoftwareModel", PROV.wasAssociatedWith),
    ])
    def test_mapping(self, graph, prop, parent):
        assert _prov_specialisations(graph)[DYN[prop]] == parent

    def test_created_by_makes_no_prov_claim(self, graph):
        """Activities carry the stamp, and ``prov:wasAttributedTo`` would infer them to be entities."""
        parents = set(graph.transitive_objects(DYN.hasCreatedBy, RDFS.subPropertyOf)) - {DYN.hasCreatedBy}
        assert parents == {DCTERMS.creator}

    def test_software_is_an_agent(self, graph):
        assert PROV.Agent in _sides(graph, DYN.SoftwareModel)
        for program in (DYN.DynaMat_Platform, DYN.LSDYNA_Solver):
            assert (program, RDF.type, DYN.SoftwareModel) in graph


# Every class a writer stamps with the commit, the deepest included: the
# shape targets dyn:ComputationalActivity, so it reaches them only through
# the gate's rdfs:subClassOf closure.
_COMPUTATIONS = [
    "JCCalibrationActivity", "ZACalibrationActivity",
    "EnsembleCalibrationActivity", "ZAEnsembleCalibrationActivity",
    "BoundsDerivationActivity", "SHPBSimulationActivity", "ModelGenerationActivity",
    "ShiftSearchActivity", "SHPBAnalysisActivity", "ConsensusActivity",
]


class TestComputationalActivityShape:

    RUN = DYN.Run_1

    def _messages(self, ontology_manager, cls_local, *triples) -> list[str]:
        """Violations of the code-version rules on a ``dyn:<cls_local>`` run with *triples*."""
        from dynamat.ontology.input_contract import augment_with_external_types, get_cached_contract

        g = Graph()
        g.add((self.RUN, RDF.type, DYN[cls_local]))
        for predicate, value in triples:
            g.add((self.RUN, predicate, value))
        contract = get_cached_contract(ontology_manager)
        report = contract.validate_graph(
            augment_with_external_types(g, contract.ontology_graph),
            merge_ontology=False, scope_subjects={str(self.RUN)},
        )
        return [i.message for i in report.errors
                if i.message.startswith(("App Commit must", "Uncommitted Changes is"))
                or "hasSoftware" in (i.path or "")]

    @pytest.mark.parametrize("cls_local", _COMPUTATIONS)
    def test_a_run_without_a_commit_passes(self, ontology_manager, cls_local):
        assert self._messages(ontology_manager, cls_local) == []

    @pytest.mark.parametrize("cls_local", _COMPUTATIONS)
    def test_a_full_record_passes(self, ontology_manager, cls_local):
        assert self._messages(
            ontology_manager, cls_local,
            (DYN.hasAppCommit, Literal(_COMMIT, datatype=XSD.string)),
            (DYN.hasUncommittedChanges, Literal(True)),
            (DYN.hasSoftware, DYN.DynaMat_Platform),
        ) == []

    @pytest.mark.parametrize("commit", ["58d4c6e8", "0.1.0+g58d4c6e8", _COMMIT.upper(), _COMMIT + ".dirty"])
    @pytest.mark.parametrize("cls_local", ["JCCalibrationActivity", "BoundsDerivationActivity"])
    def test_a_short_or_decorated_hash_is_refused(self, ontology_manager, cls_local, commit):
        found = self._messages(ontology_manager, cls_local, (DYN.hasAppCommit, Literal(commit, datatype=XSD.string)))
        assert [m.split(" must")[0] for m in found] == ["App Commit"]

    @pytest.mark.parametrize("cls_local", _COMPUTATIONS)
    def test_every_computation_is_checked(self, ontology_manager, cls_local):
        found = self._messages(
            ontology_manager, cls_local,
            (DYN.hasAppCommit, Literal("58d4c6e8", datatype=XSD.string)),
            (DYN.hasUncommittedChanges, Literal(False)),
        )
        assert sorted(m.split(" must")[0].split(" is")[0] for m in found) == ["App Commit", "Uncommitted Changes"]

    @pytest.mark.parametrize("cls_local", ["JCCalibrationActivity", "ZAEnsembleCalibrationActivity"])
    def test_the_flag_is_never_false(self, ontology_manager, cls_local):
        found = self._messages(ontology_manager, cls_local, (DYN.hasUncommittedChanges, Literal(False)))
        assert [m.split(" is")[0] for m in found] == ["Uncommitted Changes"]

    def test_a_test_is_not_checked(self, ontology_manager):
        """A laboratory activity is outside the shape: the commit belongs on the computations."""
        assert self._messages(ontology_manager, "SHPBCompression",
                              (DYN.hasAppCommit, Literal("58d4c6e8", datatype=XSD.string))) == []
