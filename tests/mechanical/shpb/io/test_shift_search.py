"""Unit tests for dynamat.mechanical.shpb.io.shift_search.

The alignment section of an SHPB test record (schema 2026-10-16): the
requested box on ``dyn:AlignmentParams``, the shifts on the test, the
``dyn:ShiftSearchActivity`` with its passes and chosen run; read in both
schemas (records written before 2026-10-16 keep the flat
``dyn:AlignmentParams`` results).

Validates that:
- the legacy golden fixture (``DYNML-SS316-0040``, search bounds
  [800, 1000] / [-3100, -3000], shifts 1000 / -3066, no seed, no shift
  source) reads as a legacy record: its bounds as the requested box, its
  shifts and front index, no seed; with no source its shifts are the
  operator's (2026-10-19), as with ``"User"``; ``"Computed"`` reads
  computed;
- a record written with :func:`add_alignment_triples` reads back equal
  (:func:`read_shift_search` == the record written, :func:`read_box` ==
  the box written), integer shifts exact through ``xsd:double`` (large and
  negative counts included), the region kept;
- a pinned box (a shift set by hand) is not written as a corridor and
  reads back as no box (a re-analysis searches an automatic one); a
  ``"Computed"`` shift with no search names the test
  (``prov:wasGeneratedBy``);
- the operator's shifts over the computed ones (2026-10-19):
  :func:`with_overrides` keeps one only when it differs, the record
  writes both (the operator's ``prov:wasDerivedFrom`` the computed one)
  and reads them back; :attr:`ShiftSearch.applied` is the operator's
  pair; :func:`user_shifts` is what a re-analysis keeps (an override, or
  a shift that is the operator's alone);
- an elastic record carries no reflected box or shift;
- the value roles: the chosen run's shifts (the search's output, no
  ``dc:source``) are ``dyn:DeterminedValue``, not the shift's entry role
  (Specified, the operator's); the test's ``"Computed"`` shift is
  Determined and the operator's ``"User"`` shift Specified;
- :func:`from_ensemble` marks a pinned axis ``User`` with no box on any
  pass, gives no method when nothing was searched, and keeps the spreads
  and the fitness at the precision the record stores them;
- :func:`replay_inputs` is the last pass's box and the chosen seed (a
  pinned axis at its value; a legacy record's stored box and seed);
- the save gate's ``dyn:ShiftResultShape``: a ``"User"`` shift needs no
  activity, a ``"Computed"`` one without ``prov:wasGeneratedBy`` is a
  violation; the activity, pass and run shapes accept the written nodes.

Ontology Terms
--------------
- ``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift`` /
  ``dyn:hasShiftSearchRegion`` / ``dyn:hasFrontIndex`` /
  ``dyn:ShiftSearchActivity`` / ``dyn:ShiftSearchPass`` /
  ``dyn:ShiftSearchRun``; the deprecated ``dyn:hasTransmittedSearchMin``
  ... of the legacy fixture

Fixtures used:
  - ``ss316_0040_test_ttl``, ``ontology_manager`` (conftest).
"""

from __future__ import annotations

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.mechanical.shpb.core.pulse_alignment import EnsembleAlignment, SearchPass
from dynamat.mechanical.shpb.io import shift_search as SS

DYN = "https://dynamat.utep.edu/ontology#"
TEST = URIRef(DYN + "T_SHPBTest")
ALIGN = URIRef(DYN + "T_SHPBTest_alignment")
NAMES = {"activity": URIRef(DYN + "T_SHPBTest_shift_search"), "pass": URIRef(DYN + "T_SHPBTest_shift_search_pass"),
         "run": URIRef(DYN + "T_SHPBTest_shift_search_run")}
PROV_GEN = URIRef("http://www.w3.org/ns/prov#wasGeneratedBy")


def _ensemble(first_t=(-12500, 4000), first_r=(-9000, -1000), shifts=(-12345, -4321), seed=7):
    """Pass 1 on the requested box (seeds 1-5), pass 2 narrow (seeds 6-10), the chosen run seed 7."""
    p1 = SearchPass(first_t, first_r, (1, 2, 3, 4, 5),
                    ((-12340, -4320), (-12345, -4321), (-12350, -4300), (-12000, -4000), (-12345, -4322)))
    box_t, box_r = (shifts[0] - 300, shifts[0] + 300), (shifts[1] - 300, shifts[1] + 300)
    p2 = SearchPass(box_t, box_r, (6, 7, 8, 9, 10),
                    ((-12344, -4321), shifts, (-12346, -4320), (-12345, -4319), (-12347, -4323)))
    return EnsembleAlignment(shifts[0], shifts[1], seed, box_t, box_r, (p1, p2))


def _written(record, form, *, elastic=False, ontology_graph=None):
    graph = Graph()
    graph.add((TEST, RDF.type, URIRef(DYN + "SHPBCompression")))
    graph.add((TEST, URIRef(DYN + "hasAlignmentParams"), ALIGN))
    graph.add((ALIGN, RDF.type, URIRef(DYN + "AlignmentParams")))
    SS.add_alignment_triples(graph, test_node=TEST, align_node=ALIGN, form=form, search=record,
                             is_elastic=elastic, names=NAMES, ontology_graph=ontology_graph)
    return graph


@pytest.fixture
def form():
    return {SS.TRANSMITTED_SHIFT: SS.box_dict(-12500, 4000), SS.REFLECTED_SHIFT: SS.box_dict(-9000, -1000),
            SS.SHIFT_SEARCH_REGION: SS.REGION_INDIVIDUALS["toe"]}


class TestLegacyRecord:
    def test_the_fixture_reads_as_a_legacy_record(self, ss316_0040_test_ttl):
        graph = Graph().parse(ss316_0040_test_ttl, format="turtle")
        test = URIRef(DYN + "DYNML_SS316_0040_SHPBTest")
        assert SS.is_legacy(graph, test)
        box = SS.read_box(graph, test, is_elastic=False)
        assert SS.box_of(box, "transmitted") == (800, 1000) and SS.box_of(box, "reflected") == (-3100, -3000)
        assert SS.SHIFT_SEARCH_REGION not in box
        record = SS.read_shift_search(graph, test, is_elastic=False)
        assert record.legacy and record.shifts == (1000, -3066) and record.seed is None
        # no dyn:hasShiftSource: the operator's (2026-10-19)
        assert record.front_index == 4681 and record.source(False) == "User"
        assert SS.user_shifts(record, is_elastic=False) == (1000, -3066)
        assert SS.replay_inputs(record, box, is_elastic=False) == ((800, 1000), (-3100, -3000), None)

    def test_a_legacy_user_record_is_user_per_shift(self, ss316_0040_test_ttl):
        graph = Graph().parse(ss316_0040_test_ttl, format="turtle")
        test = URIRef(DYN + "DYNML_SS316_0040_SHPBTest")
        align = SS.alignment_node(graph, test)
        graph.add((align, URIRef(DYN + "hasShiftSource"), Literal("User", datatype=XSD.string)))
        record = SS.read_shift_search(graph, test, is_elastic=False)
        assert (record.source_t, record.source_r) == ("User", "User")

    def test_a_legacy_computed_record_is_computed(self, ss316_0040_test_ttl):
        graph = Graph().parse(ss316_0040_test_ttl, format="turtle")
        test = URIRef(DYN + "DYNML_SS316_0040_SHPBTest")
        graph.add((SS.alignment_node(graph, test), URIRef(DYN + "hasShiftSource"),
                   Literal("Computed", datatype=XSD.string)))
        record = SS.read_shift_search(graph, test, is_elastic=False)
        assert record.source(False) == "Computed" and SS.user_shifts(record, is_elastic=False) == (None, None)

    def test_a_pinned_legacy_box_is_no_search_box(self, ss316_0040_test_ttl):
        graph = Graph().parse(ss316_0040_test_ttl, format="turtle")
        test = URIRef(DYN + "DYNML_SS316_0040_SHPBTest")
        align = SS.alignment_node(graph, test)
        for prop, value in (("hasTransmittedSearchMin", 1000), ("hasTransmittedSearchMax", 1000)):
            graph.set((align, URIRef(DYN + prop), Literal(value, datatype=XSD.integer)))
        box = SS.read_box(graph, test, is_elastic=False)
        assert SS.box_of(box, "transmitted") is None and SS.box_of(box, "reflected") == (-3100, -3000)


class TestRoundTrip:
    def test_written_record_reads_back_equal(self, form):
        record = SS.from_ensemble(_ensemble(), ensemble=True, fitness=0.73306868362, front_index=5127,
                                  is_elastic=False)
        graph = _written(record, form)
        assert not SS.is_legacy(graph, TEST)
        assert SS.read_shift_search(graph, TEST, is_elastic=False) == record
        box = SS.read_box(graph, TEST, is_elastic=False)
        assert box == {k: v for k, v in form.items()}
        # integer sample counts are exact through xsd:double
        assert record.shifts == (-12345, -4321) and record.passes[0].bounds_t == (-12500, 4000)
        assert (TEST, URIRef(DYN + "hasShiftSearch"), NAMES["activity"]) in graph
        qv = graph.value(TEST, URIRef(SS.TRANSMITTED_SHIFT))
        assert graph.value(qv, PROV_GEN) == NAMES["activity"]
        assert graph.value(qv, URIRef("http://qudt.org/schema/qudt/unit")) == URIRef(
            "http://qudt.org/vocab/unit/UNITLESS")

    def test_a_pinned_box_is_a_user_result_not_a_corridor(self, form):
        form = {**form, SS.TRANSMITTED_SHIFT: SS.box_dict(250, 250)}
        result = _ensemble(first_t=(250, 250), shifts=(250, -4321))
        record = SS.from_ensemble(result, ensemble=True, fitness=0.5, front_index=10, is_elastic=False)
        assert (record.source_t, record.source_r) == ("User", "Computed")
        assert all(p.bounds_t is None for p in record.passes)
        graph = _written(record, form)
        assert graph.value(ALIGN, URIRef(SS.TRANSMITTED_SHIFT)) is None
        qv = graph.value(TEST, URIRef(SS.TRANSMITTED_SHIFT))
        assert str(graph.value(qv, URIRef("http://purl.org/dc/terms/source"))) == "User"
        assert graph.value(qv, PROV_GEN) is None
        assert SS.box_of(SS.read_box(graph, TEST, is_elastic=False), "transmitted") is None
        assert SS.read_shift_search(graph, TEST, is_elastic=False) == record
        assert SS.replay_inputs(record, form, is_elastic=False)[0] == (250, 250)

    def test_a_computed_shift_without_a_search_names_the_test(self, form):
        record = SS.ShiftSearch(1000, -3066, "Computed", "Computed", front_index=4681)
        graph = _written(record, form)
        assert graph.value(graph.value(TEST, URIRef(SS.TRANSMITTED_SHIFT)), PROV_GEN) == TEST
        assert graph.value(TEST, URIRef(DYN + "hasShiftSearch")) is None

    def test_elastic_has_no_reflected_box_or_shift(self, form):
        p1 = SearchPass((-300, 300), (0, 0), (1, 2), ((10, 0), (12, 0)))
        result = EnsembleAlignment(10, 0, 1, (-300, 300), (0, 0), (p1,))
        record = SS.from_ensemble(result, ensemble=False, fitness=0.9, front_index=3, is_elastic=True)
        graph = _written(record, form, elastic=True)
        assert (None, URIRef(SS.REFLECTED_SHIFT), None) not in graph
        assert SS.read_shift_search(graph, TEST, is_elastic=True) == record
        assert SS.REFLECTED_SHIFT not in SS.read_box(graph, TEST, is_elastic=True)
        assert SS.replay_inputs(record, form, is_elastic=True) == ((-300, 300), (0, 0), 1)


class TestValueRoles:
    """The role each written shift is typed with."""

    @staticmethod
    def _roles(graph, node, prop):
        from dynamat.ontology.value_roles import role_of_node

        return sorted(role_of_node(graph, v) for v in graph.objects(node, URIRef(prop)))

    def test_the_chosen_runs_shifts_are_determined(self, form):
        record = SS.from_ensemble(_ensemble(), ensemble=True, fitness=0.5, front_index=1, is_elastic=False)
        graph = _written(record, form)
        for prop in (SS.TRANSMITTED_SHIFT, SS.REFLECTED_SHIFT):
            assert self._roles(graph, NAMES["run"], prop) == ["Determined"]

    def test_with_the_ontology_the_run_is_not_the_entry_role(self, ontology_manager, form):
        from dynamat.ontology.value_roles import entry_role

        assert entry_role(ontology_manager.graph, SS.TRANSMITTED_SHIFT) == "Specified"
        record = SS.with_overrides(
            SS.from_ensemble(_ensemble(), ensemble=True, fitness=0.5, front_index=1, is_elastic=False),
            -12000, None, is_elastic=False)
        graph = _written(record, form, ontology_graph=ontology_manager.graph)
        assert self._roles(graph, NAMES["run"], SS.TRANSMITTED_SHIFT) == ["Determined"]
        # the test: the search's shift and the operator's over it
        assert self._roles(graph, TEST, SS.TRANSMITTED_SHIFT) == ["Determined", "Specified"]
        assert self._roles(graph, TEST, SS.REFLECTED_SHIFT) == ["Determined"]


class TestOperatorShifts:
    """The operator's shifts over the computed ones (2026-10-19)."""

    def _record(self):
        return SS.from_ensemble(_ensemble(), ensemble=True, fitness=0.5, front_index=5127, is_elastic=False)

    def test_equal_is_no_override(self):
        record = SS.with_overrides(self._record(), -12345, -4321, is_elastic=False)
        assert (record.user_t, record.user_r) == (None, None) and not record.overridden
        assert record.applied == record.shifts and record.source(False) == "Computed"

    def test_different_is_applied_and_written_beside_the_computed(self, form):
        record = SS.with_overrides(self._record(), -12000, None, is_elastic=False)
        assert record.applied == (-12000, -4321) and record.applied_sources == ("User", "Computed")
        assert record.shifts == (-12345, -4321) and record.source(False) == "Computed"
        graph = _written(record, form)
        values = {str(graph.value(v, URIRef("http://purl.org/dc/terms/source"))): v
                  for v in graph.objects(TEST, URIRef(SS.TRANSMITTED_SHIFT))}
        assert set(values) == {"Computed", "User"}
        assert graph.value(values["User"], URIRef("http://www.w3.org/ns/prov#wasDerivedFrom")) == values["Computed"]
        assert graph.value(values["Computed"], PROV_GEN) == NAMES["activity"]
        assert len(list(graph.objects(TEST, URIRef(SS.REFLECTED_SHIFT)))) == 1
        assert SS.read_shift_search(graph, TEST, is_elastic=False) == record
        assert SS.user_shifts(record, is_elastic=False) == (-12000, None)

    def test_overrides_are_replaced_not_stacked(self):
        record = SS.with_overrides(self._record(), -12000, -4000, is_elastic=False)
        again = SS.with_overrides(record, None, -4100, is_elastic=False)
        assert (again.user_t, again.user_r) == (None, -4100)

    def test_a_shift_without_a_computed_value_takes_the_operators(self):
        lone = SS.ShiftSearch(1000, -3066, "User", "User")
        record = SS.with_overrides(lone, 1010, None, is_elastic=False)
        assert record.shifts == (1010, -3066) and record.user_t is None and record.source(False) == "User"

    def test_elastic_has_one_shift(self):
        record = SS.with_overrides(self._record(), -12000, -4000, is_elastic=True)
        assert record.user_r is None and SS.user_shifts(record, is_elastic=True) == (-12000, None)


class TestFromEnsemble:
    def test_nothing_searched_has_no_method(self):
        p1 = SearchPass((5, 5), (-3, -3), (1,), ((5, -3),))
        record = SS.from_ensemble(EnsembleAlignment(5, -3, 1, (5, 5), (-3, -3), (p1,)), ensemble=True,
                                  fitness=0.1, front_index=None, is_elastic=False)
        assert record.method is None and not record.passes and record.source(False) == "User"

    def test_precision_is_the_records(self):
        record = SS.from_ensemble(_ensemble(), ensemble=True, fitness=0.733068683625075, front_index=1,
                                  is_elastic=False)
        from dynamat.ontology.core.precision import round_significant

        assert record.fitness == 0.7330687
        raw = _ensemble().passes[0].spread
        assert record.passes[0].spread == tuple(round_significant(v) for v in raw)
        assert record.passes[0].spread != raw          # the raw std carries more digits than the record

    def test_replay_inputs_are_the_last_pass_and_the_chosen_seed(self):
        record = SS.from_ensemble(_ensemble(), ensemble=True, fitness=0.5, front_index=1, is_elastic=False)
        assert SS.replay_inputs(record, {}, is_elastic=False) == ((-12645, -12045), (-4621, -4021), 7)
        assert record.first_seed == 1 and record.uncertainty("transmitted") == record.passes[-1].spread[0]


class TestGate:
    """``dyn:ShiftResultShape`` and the search shapes, through the save gate's contract."""

    @staticmethod
    def _violations(om, graph, path_fragment):
        from dynamat.ontology.input_contract import augment_with_external_types, get_cached_contract

        report = get_cached_contract(om).validate_graph(
            augment_with_external_types(graph, om.graph), merge_ontology=False)
        return [v for v in report.to_validation_result().violations
                if path_fragment in str(getattr(v, "result_path", "") or "")
                or path_fragment in str(getattr(v, "source_shape", "") or "")
                or path_fragment in str(getattr(v, "message", "") or "")]

    def test_user_needs_no_activity_computed_does(self, ontology_manager, form):
        user = _written(SS.ShiftSearch(1000, -3066, "User", "User", front_index=1), form)
        assert not self._violations(ontology_manager, user, "Shift")
        computed = _written(SS.ShiftSearch(1000, -3066, "Computed", "Computed", front_index=1), form)
        bnode = computed.value(TEST, URIRef(SS.TRANSMITTED_SHIFT))
        computed.remove((bnode, PROV_GEN, None))
        assert self._violations(ontology_manager, computed, "hasTransmittedShift")

    def test_the_search_nodes_conform(self, ontology_manager, form):
        record = SS.from_ensemble(_ensemble(), ensemble=True, fitness=0.5, front_index=1, is_elastic=False)
        graph = _written(record, form)
        graph.add((NAMES["activity"], URIRef(DYN + "hasUser"), URIRef(DYN + "User_X")))
        graph.add((URIRef(DYN + "User_X"), RDF.type, URIRef(DYN + "User")))
        assert not self._violations(ontology_manager, graph, "ShiftSearch")
        assert not self._violations(ontology_manager, graph, "BoundsQuantityValue")
