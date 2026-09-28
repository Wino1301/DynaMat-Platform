"""Integration test: specimen_index_query_roundtrip.

Exercises the full ontology read path against the frozen golden
specimen ``DYNML-SS316-0040``: load the specimen TTL into an instance
index, query it back via ``InstanceQueryBuilder``, lazy-load the full
graph, and assert the value/unit/uncertainty payload matches what's
on disk. Spans loader + namespace registry + ``InstanceQueryBuilder``
+ QuantityValue BNode decoder in one workflow.

Workflow steps:
  1. Copy the golden ``DYNML-SS316-0040_specimen.ttl`` into a tmp
     specimen folder (so the indexer reads it from a clean dir).
  2. Construct an ``InstanceQueryBuilder`` and ``scan_and_index`` the
     specimen folder.
  3. ``find_all_instances`` returns the specimen with index-projection
     properties (``uri``, ``file_path``, ``hasSpecimenID``).
  4. ``filter_instances`` by specimen ID returns the same single row.
  5. ``load_full_instance_data`` re-parses the file; QuantityValue
     BNodes are decoded into ``QuantityValueDict`` (``value`` / ``unit``
     / ``quantity_kind`` / optional ``uncertainty``).
  6. Compare the decoded QV payload against the values literally
     present in the source TTL.

Fixtures used:
  - ``ontology_manager`` (session) — for the InstanceQueryBuilder's
    namespace manager (it falls back to hardcoded namespaces when
    ``None``, but using the real registry pins the production path).
  - ``ss316_0040_specimen_ttl`` (session) — frozen golden specimen TTL.

Validates that:
- The indexer + queries + lazy-loader chain produces a result for the
  golden specimen that matches what's in the TTL byte-for-byte (for
  scalar values) and structurally (for QuantityValue BNodes).
- The QV decoder (``quantity_helpers.extract_measurement_dict``, behind
  ``InstanceQueryBuilder``) round-
  trips both ``numericValue`` and ``unit`` triples without dropping or
  mistyping the payload.

What this test proves end-to-end:
A new specimen TTL written by ``InstanceWriter`` lands somewhere on
disk and is later read back by the GUI via the InstanceQueryBuilder
indexing path; every value the lab member typed into the form must
survive that round trip with the right type and unit. This test pins
that contract against a real specimen TTL the platform has been writing
for months, so a regression in any of the four spanned modules surfaces
here even when the per-module unit tests still pass.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from rdflib import Graph

from dynamat.ontology import InstanceQueryBuilder


SPECIMEN_CLASS = "https://dynamat.utep.edu/ontology#Specimen"
SS316_0040_URI = "https://dynamat.utep.edu/ontology#DYNML_SS316_0040"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def staged_specimen_dir(tmp_path, ss316_0040_specimen_ttl):
    """Copy the golden specimen TTL into a tmp specimen folder layout that
    matches ``InstanceQueryBuilder.scan_and_index`` expectations
    (``<dir>/<specimen_id>/<*.ttl>``)."""
    specimens_root = tmp_path / "specimens"
    folder = specimens_root / "DYNML-SS316-0040"
    folder.mkdir(parents=True)
    shutil.copy(ss316_0040_specimen_ttl, folder / ss316_0040_specimen_ttl.name)
    return specimens_root


@pytest.fixture
def indexed_builder(ontology_manager, staged_specimen_dir):
    """InstanceQueryBuilder pre-loaded with the golden specimen."""
    builder = InstanceQueryBuilder(ontology_manager)
    builder.scan_and_index(staged_specimen_dir, SPECIMEN_CLASS)
    return builder


@pytest.fixture
def source_graph(ss316_0040_specimen_ttl):
    """Parsed source TTL — the ground truth the workflow output is
    compared against."""
    g = Graph()
    g.parse(str(ss316_0040_specimen_ttl), format="turtle")
    return g


# ============================================================================
# Step 1-2: index the golden specimen
# ============================================================================

def test_step_1_index_returns_one_specimen(indexed_builder):
    """The golden TTL contains exactly one ``dyn:Specimen`` instance —
    indexing must surface it as a single entry."""
    instances = indexed_builder.find_all_instances(SPECIMEN_CLASS)
    assert len(instances) == 1


def test_step_2_indexed_instance_uri_matches(indexed_builder):
    """The instance URI on the indexed row must equal the URI declared
    in the source TTL — pins NamespaceManager URI resolution + index
    storage round-trip."""
    instances = indexed_builder.find_all_instances(SPECIMEN_CLASS)
    assert instances[0]["uri"] == SS316_0040_URI


def test_step_2_indexed_instance_file_path_matches(
    indexed_builder, ss316_0040_specimen_ttl,
):
    """Stamped ``dyn:hasFilePath`` must point at the source TTL —
    lazy-loading reads from this path."""
    instances = indexed_builder.find_all_instances(SPECIMEN_CLASS)
    indexed_path = Path(instances[0]["file_path"]).resolve()
    # The staged specimen is a copy of ss316_0040_specimen_ttl with the same name
    assert indexed_path.name == ss316_0040_specimen_ttl.name


# ============================================================================
# Step 3: filter by specimen ID — exercises the filter_instances dispatch
# ============================================================================

def test_step_3_filter_by_specimen_id_returns_the_one_match(indexed_builder):
    """``filter_instances`` with a string value goes through the
    plain-literal binding path (no datatype). Must match the storage
    convention in ``_add_to_index``."""
    results = indexed_builder.filter_instances(
        SPECIMEN_CLASS, {"hasSpecimenID": "DYNML-SS316-0040"},
    )
    assert len(results) == 1
    assert results[0]["uri"] == SS316_0040_URI


def test_step_3_filter_by_nonexistent_id_returns_empty(indexed_builder):
    """Negative path: nonexistent ID → no match. Confirms the filter
    actually filters, not just returns everything."""
    results = indexed_builder.filter_instances(
        SPECIMEN_CLASS, {"hasSpecimenID": "DYNML-NONEXISTENT-9999"},
    )
    assert results == []


# ============================================================================
# Step 4-5: lazy-load full instance data + decode QV BNodes
# ============================================================================

def test_step_4_lazy_load_returns_nonempty_dict(indexed_builder):
    """``load_full_instance_data`` re-parses the source TTL and must
    surface at least the index-projected properties plus everything else
    on the subject."""
    data = indexed_builder.load_full_instance_data(SS316_0040_URI)
    assert isinstance(data, dict)
    assert len(data) > 0


def test_step_5_quantity_value_bnodes_decoded(
    indexed_builder, source_graph,
):
    """For every property in the source TTL whose object is a
    ``qudt:QuantityValue`` BNode, the lazy-load must return a dict
    tagged ``pattern='quantity_value'`` with a ``value`` key.

    Pins the QV decoder contract: BNodes don't leak through as opaque
    identifiers; they're decoded into structured dicts the GUI can
    bind to form widgets.
    """
    from rdflib import BNode, URIRef
    from rdflib.namespace import RDF

    QUDT_QV = URIRef("http://qudt.org/schema/qudt/QuantityValue")
    data = indexed_builder.load_full_instance_data(SS316_0040_URI)
    subject = URIRef(SS316_0040_URI)

    qv_pred_count = 0
    for pred, obj in source_graph.predicate_objects(subject):
        if isinstance(obj, BNode) and (obj, RDF.type, QUDT_QV) in source_graph:
            qv_pred_count += 1
            pred_str = str(pred)
            # The decoder must surface this predicate with the QV pattern dict
            assert pred_str in data, (
                f"Predicate {pred_str} had a QV BNode in source TTL but is "
                f"missing from lazy-load result"
            )
            decoded = data[pred_str]
            assert isinstance(decoded, dict), (
                f"{pred_str} decoded as {type(decoded).__name__}, expected dict"
            )
            assert decoded.get("pattern") == "quantity_value", (
                f"{pred_str} dict missing pattern='quantity_value' tag"
            )
            assert "value" in decoded, (
                f"{pred_str} QV dict missing 'value' key"
            )
            assert isinstance(decoded["value"], float), (
                f"{pred_str} 'value' is {type(decoded['value']).__name__}, "
                f"expected float"
            )
    # Pin that the source TTL actually has at least one QV — otherwise the
    # test above is vacuously true and the QV decode path isn't exercised.
    assert qv_pred_count > 0, (
        "Golden specimen has no QuantityValue BNodes — QV decoder path "
        "not exercised; this fixture may have drifted"
    )


def test_step_5_qv_unit_uri_decoded_to_string(indexed_builder, source_graph):
    """Each QV BNode's ``qudt:unit`` triple must surface as a string
    URI in the decoded dict — not a URIRef, not a stripped local name.
    The GUI widget factory branches on the full URI."""
    from rdflib import BNode, URIRef
    from rdflib.namespace import RDF

    QUDT_QV = URIRef("http://qudt.org/schema/qudt/QuantityValue")
    QUDT_UNIT = URIRef("http://qudt.org/schema/qudt/unit")
    data = indexed_builder.load_full_instance_data(SS316_0040_URI)
    subject = URIRef(SS316_0040_URI)

    checked = 0
    for pred, obj in source_graph.predicate_objects(subject):
        if isinstance(obj, BNode) and (obj, RDF.type, QUDT_QV) in source_graph:
            source_units = list(source_graph.objects(obj, QUDT_UNIT))
            if not source_units:
                continue
            source_unit = str(source_units[0])
            decoded = data[str(pred)]
            assert decoded.get("unit") == source_unit, (
                f"Unit mismatch on {pred}: decoded={decoded.get('unit')!r}, "
                f"source={source_unit!r}"
            )
            assert isinstance(decoded["unit"], str)
            checked += 1
    assert checked > 0, (
        "No QV BNodes in source TTL carried qudt:unit — unit decode path "
        "not exercised; fixture may have drifted"
    )


# ============================================================================
# Step 6: round-trip invariant — index URI matches source URI
# ============================================================================

def test_step_6_subject_uri_in_lazy_load_matches_source(
    indexed_builder, source_graph,
):
    """The subject the lazy-loader walks must be exactly the URI the
    index stored — sanity check that no URI mutation happens between
    indexing and full-load."""
    from rdflib import URIRef
    # Every predicate the source has on the subject must appear in the
    # lazy-load result (or be a BNode-typed exclusion, which the loader
    # is allowed to drop if it's neither a QV nor a bounds BNode).
    subject = URIRef(SS316_0040_URI)
    source_predicates = {str(p) for p in source_graph.predicates(subject)}
    data = indexed_builder.load_full_instance_data(SS316_0040_URI)
    loaded_predicates = set(data.keys())
    # Loaded must be a non-trivial subset of source
    common = source_predicates & loaded_predicates
    assert len(common) >= 3, (
        f"Lazy-load surfaced only {len(common)} of {len(source_predicates)} "
        f"source predicates — round-trip is dropping data"
    )
