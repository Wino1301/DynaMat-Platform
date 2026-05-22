"""Tests for the SHACL per-file closure helpers in export_page and the
contract cache in input_contract.

These surfaces were introduced by the SHACL validation performance
refactor (per-file + cross-ref closure + contract caching) and are
separate from the general ExportPage widget tests in
``test_export_page.py``.

Validates that:
- ``_build_type_index`` collects all ``rdf:type`` objects from every
  per-file graph keyed by ``str(subject)``.
- ``_build_type_index`` returns an empty dict for graphs with no
  rdf:type triples.
- ``_build_type_index`` merges type sets across multiple files when
  the same URI appears with different types in different files.
- ``_augment_with_cross_refs`` returns a new graph that is a superset
  of the original (no mutation of input).
- ``_augment_with_cross_refs`` injects ``rdf:type`` stubs for objects
  that appear as objects in the file but whose subjects are absent.
- ``_augment_with_cross_refs`` does NOT inject stubs for objects
  already defined as subjects in the same file.
- ``_augment_with_cross_refs`` ignores literal objects (only URIRef
  objects are candidates for cross-ref injection).
- ``get_cached_contract`` returns the same object on repeated calls
  with the same om identity + reload_count.
- ``get_cached_contract`` returns a fresh contract when
  ``om.reload_count`` increments (stale eviction).
- ``get_cached_contract`` returns independent contracts for distinct
  OntologyManager instances.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.export_page import (
    _augment_with_cross_refs,
    _build_type_index,
)
from dynamat.gui.widgets.analysis.shared.input_contract import (
    InputContract,
    _CONTRACT_CACHE,
    get_cached_contract,
)

EX = Namespace("http://example.org/test#")


# ============================================================================
# Helpers
# ============================================================================

def _graph(*triples) -> Graph:
    g = Graph()
    for t in triples:
        g.add(t)
    return g


# ============================================================================
# _build_type_index
# ============================================================================

class TestBuildTypeIndex:

    def test_empty_when_no_type_triples(self):
        g = _graph((EX.a, EX.hasName, Literal("Alice")))
        result = _build_type_index({Path("f.ttl"): g})
        assert result == {}

    def test_single_file_single_type(self):
        g = _graph((EX.activity, RDF.type, EX.Activity))
        result = _build_type_index({Path("f.ttl"): g})
        assert str(EX.activity) in result
        assert EX.Activity in result[str(EX.activity)]

    def test_single_file_multiple_types_same_uri(self):
        g = _graph(
            (EX.node, RDF.type, EX.ClassA),
            (EX.node, RDF.type, EX.ClassB),
        )
        result = _build_type_index({Path("f.ttl"): g})
        assert {EX.ClassA, EX.ClassB} <= result[str(EX.node)]

    def test_merged_across_multiple_files(self):
        g1 = _graph((EX.node, RDF.type, EX.ClassA))
        g2 = _graph((EX.node, RDF.type, EX.ClassB))
        result = _build_type_index({
            Path("f1.ttl"): g1,
            Path("f2.ttl"): g2,
        })
        assert EX.ClassA in result[str(EX.node)]
        assert EX.ClassB in result[str(EX.node)]

    def test_separate_uris_separate_entries(self):
        g = _graph(
            (EX.A, RDF.type, EX.ClassA),
            (EX.B, RDF.type, EX.ClassB),
        )
        result = _build_type_index({Path("f.ttl"): g})
        assert str(EX.A) in result
        assert str(EX.B) in result
        assert EX.ClassA in result[str(EX.A)]
        assert EX.ClassB in result[str(EX.B)]


# ============================================================================
# _augment_with_cross_refs
# ============================================================================

class TestAugmentWithCrossRefs:

    def test_does_not_mutate_input_graph(self):
        g = _graph(
            (EX.card, RDF.type, EX.Card),
            (EX.card, EX.generatedBy, EX.activity),
        )
        type_index = {str(EX.activity): {EX.Activity}}
        before = len(g)
        _augment_with_cross_refs(g, type_index)
        assert len(g) == before

    def test_returned_graph_is_superset(self):
        g = _graph((EX.card, RDF.type, EX.Card))
        augmented = _augment_with_cross_refs(g, {})
        for triple in g:
            assert triple in augmented

    def test_injects_type_stub_for_absent_object(self):
        # EX.activity appears as object but has no subject in the file.
        g = _graph(
            (EX.card, RDF.type, EX.Card),
            (EX.card, EX.generatedBy, EX.activity),
        )
        type_index = {str(EX.activity): {EX.Activity}}
        augmented = _augment_with_cross_refs(g, type_index)
        assert (EX.activity, RDF.type, EX.Activity) in augmented

    def test_no_stub_for_object_already_in_file_as_subject(self):
        # EX.activity appears as both subject and object — no injection needed.
        g = _graph(
            (EX.card, EX.generatedBy, EX.activity),
            (EX.activity, RDF.type, EX.Activity),
        )
        type_index = {str(EX.activity): {EX.Activity}}
        before_augmented = _augment_with_cross_refs(g, type_index)
        # Count must equal original (no new triples added for already-present subject)
        assert len(before_augmented) == len(g)

    def test_ignores_literal_objects(self):
        g = _graph((EX.card, EX.hasName, Literal("MyCard")))
        type_index = {}
        augmented = _augment_with_cross_refs(g, type_index)
        # Only the original triple; no type stubs for the literal.
        assert len(augmented) == 1

    def test_no_injection_when_type_index_misses_uri(self):
        g = _graph((EX.card, EX.generatedBy, EX.activity))
        # activity not in type_index
        augmented = _augment_with_cross_refs(g, {})
        assert len(augmented) == 1

    def test_multiple_type_objects_all_injected(self):
        g = _graph((EX.card, EX.generatedBy, EX.activity))
        type_index = {str(EX.activity): {EX.BaseClass, EX.SubClass}}
        augmented = _augment_with_cross_refs(g, type_index)
        assert (EX.activity, RDF.type, EX.BaseClass) in augmented
        assert (EX.activity, RDF.type, EX.SubClass) in augmented


# ============================================================================
# get_cached_contract
# ============================================================================

class TestGetCachedContract:

    @pytest.fixture(autouse=True)
    def clear_cache(self):
        """Ensure a clean cache state for each test to avoid cross-test pollution."""
        _CONTRACT_CACHE.clear()
        yield
        _CONTRACT_CACHE.clear()

    def _make_om(self, reload_count: int = 0) -> MagicMock:
        om = MagicMock()
        om.reload_count = reload_count
        om.graph = Graph()
        return om

    def test_returns_input_contract_instance(self):
        om = self._make_om()
        contract = get_cached_contract(om)
        assert isinstance(contract, InputContract)

    def test_same_object_on_repeated_call(self):
        om = self._make_om()
        c1 = get_cached_contract(om)
        c2 = get_cached_contract(om)
        assert c1 is c2

    def test_fresh_contract_after_reload_count_increments(self):
        om = self._make_om(reload_count=0)
        c1 = get_cached_contract(om)

        # Simulate an ontology reload: reload_count increments.
        om.reload_count = 1
        c2 = get_cached_contract(om)

        assert c2 is not c1

    def test_stale_entry_evicted_on_reload(self):
        """After reload, the old (id, 0) key should not remain in the cache."""
        om = self._make_om(reload_count=0)
        get_cached_contract(om)
        stale_key = (id(om), 0)
        assert stale_key in _CONTRACT_CACHE

        om.reload_count = 1
        get_cached_contract(om)

        assert stale_key not in _CONTRACT_CACHE

    def test_independent_contracts_for_different_managers(self):
        om1 = self._make_om()
        om2 = self._make_om()
        c1 = get_cached_contract(om1)
        c2 = get_cached_contract(om2)
        assert c1 is not c2

    def test_contract_uses_manager_graph(self):
        om = self._make_om()
        contract = get_cached_contract(om)
        assert contract.ontology_graph is om.graph
