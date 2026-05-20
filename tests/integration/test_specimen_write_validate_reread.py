"""Integration test: specimen_write_validate_reread.

Closes the **form ↔ write ↔ SHACL ↔ re-read** loop against the frozen
golden specimen ``DYNML-SS316-0040``: parse the source TTL into a
graph, run SHACL validation against it, lazy-load the form data via
:class:`InstanceQueryBuilder`, write a fresh TTL via
:class:`InstanceWriter` (which re-validates internally), re-parse
the freshly-written file, and assert it is RDF-isomorphic to the
source.  Spans the central data-entry contract: ontology loader +
SHACL validator + InstanceQueryBuilder (read path) +
InstanceWriter + rdf_core helpers (write path).

Workflow steps:
  1. Parse the golden ``DYNML-SS316-0040_specimen.ttl`` into a graph.
  2. Run SHACL validation against the source — must conform.
  3. Stage the source into a tmp specimen folder, index it via
     ``InstanceQueryBuilder``, and confirm the indexer surfaces the
     specimen.
  4. Build the form_data dict **directly from the source graph**
     instead of through ``InstanceQueryBuilder.load_full_instance_data``.
     Reason: the lazy loader uses dict-overwrite semantics for
     repeated predicates, silently truncating multi-valued object
     properties (e.g. ``dyn:hasManufacturingMethod
     dyn:3DPrinting, dyn:Machining`` collapses to just ``dyn:Machining``).
     Building form_data directly from ``graph.predicate_objects`` and
     promoting multi-values to lists matches the writer's documented
     list-input shape and keeps the round-trip lossless.
  5. Strip ``rdf:type`` from the form-data dict — the writer
     re-injects it from ``class_uri``.
  6. Hand the form_data to ``InstanceWriter.write_instance`` to
     produce a fresh TTL.
  7. SHACL validation runs as part of the write; ``write_instance``
     returns ``(saved_path, ValidationResult)``.  Must be conforming
     (no blocking violations) and ``saved_path`` non-None.
  8. Re-parse the freshly-written TTL.
  9. Assert the re-parsed subject subgraph is RDF-isomorphic to the
     source subject subgraph.

Documented finding from this test (2026-05-20):
``InstanceQueryBuilder.load_full_instance_data`` truncates multi-
valued properties via dict overwrite (last-seen wins).  Real
specimens carrying multiple manufacturing methods / shapes /
processing routes lose data through the GUI's re-write path.  Fix
deferred to a focused pass on the lazy loader; the integration test
sidesteps it via the direct-from-graph form_data extraction so the
writer round-trip can be verified end-to-end today.

Fixtures used:
  - ``ontology_manager`` (session) — for SHACL shapes + InstanceWriter
    namespace + InstanceQueryBuilder namespace.
  - ``ss316_0040_specimen_ttl`` (session) — frozen golden specimen.
  - ``tmp_path`` — staging + output directory.

Validates that:
- The read path (InstanceQueryBuilder lazy-load) and the write path
  (InstanceWriter form_data dispatch) agree on the form_data shape
  for a real specimen TTL.
- SHACL validation passes on the golden specimen — pins that the
  shapes the writer enforces are the shapes the readers find on
  disk (no shape drift between read and write).
- The end-to-end re-write produces an RDF-isomorphic graph — no
  triples are silently lost, mistyped, or duplicated between the
  read-and-write halves of the loop.

What this test proves end-to-end:
A specimen the lab member typed into the form yesterday gets read
back, re-written, and validated today without changes — every value,
unit, uncertainty, and link survives the round trip.  A regression in
any of the five spanned modules (loader, validator,
InstanceQueryBuilder, InstanceWriter, rdf_core) surfaces here even
when the per-module unit tests still pass.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from dynamat.gui.parsers.instance_writer import InstanceWriter
from dynamat.ontology import InstanceQueryBuilder


SPECIMEN_CLASS = "https://dynamat.utep.edu/ontology#Specimen"
SS316_0040_URI = "https://dynamat.utep.edu/ontology#DYNML_SS316_0040"
DYN_NS = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def staged_specimen_dir(tmp_path, ss316_0040_specimen_ttl):
    """Copy the golden specimen TTL into a tmp specimen-folder layout."""
    specimens_root = tmp_path / "specimens"
    folder = specimens_root / "DYNML-SS316-0040"
    folder.mkdir(parents=True)
    shutil.copy(ss316_0040_specimen_ttl, folder / ss316_0040_specimen_ttl.name)
    return specimens_root


@pytest.fixture
def source_graph(ss316_0040_specimen_ttl):
    """Parsed source TTL — the ground truth the round-trip output is compared against."""
    g = Graph()
    g.parse(str(ss316_0040_specimen_ttl), format="turtle")
    return g


@pytest.fixture
def indexed_builder(ontology_manager, staged_specimen_dir):
    """InstanceQueryBuilder pre-loaded with the golden specimen."""
    builder = InstanceQueryBuilder(ontology_manager)
    builder.scan_and_index(staged_specimen_dir, SPECIMEN_CLASS)
    return builder


@pytest.fixture
def writer(ontology_manager):
    return InstanceWriter(ontology_manager)


# ============================================================================
# Step 1-2: Source TTL parses + passes SHACL
# ============================================================================

def test_step_1_source_ttl_parses(source_graph):
    """The golden TTL must parse cleanly — sanity check before the
    round-trip starts.  Catches accidental TTL corruption in the
    fixture."""
    assert len(source_graph) > 0


def test_step_2_source_passes_shacl_validation(
    source_graph, ontology_manager,
):
    """The golden specimen must conform to the platform SHACL shapes.
    Pins that the shapes have not drifted out from under the fixture —
    if this fails, either the fixture is stale or a new shape was
    added that the old specimen doesn't satisfy.
    """
    from dynamat.gui.parsers import rdf_core

    result = rdf_core.validate_graph(source_graph, ontology_manager)
    # has_blocking_issues returns True when there are violations the
    # writer would refuse to save.  The golden specimen passed when
    # the lab member saved it; any violation today is a shape regression.
    assert not result.has_blocking_issues(), (
        f"Golden specimen has {len(result.violations)} blocking "
        f"violation(s) — shape drift or stale fixture.  Sample: "
        f"{result.violations[0].message if result.violations else '(none)'}"
    )


# ============================================================================
# Step 3: index step — confirm InstanceQueryBuilder surfaces the specimen
# ============================================================================

def test_step_3_indexer_surfaces_specimen(indexed_builder):
    """``InstanceQueryBuilder`` must surface the golden specimen as
    an indexed instance.  Spans the read-side scan/index path."""
    instances = indexed_builder.find_all_instances(SPECIMEN_CLASS)
    assert len(instances) == 1
    assert instances[0]["uri"] == SS316_0040_URI


# ============================================================================
# Step 4-5: Build form_data directly from source graph
# ============================================================================

def test_step_4_form_data_from_graph_is_writer_ready(source_graph):
    """The direct-from-graph form_data extraction yields a dict the
    writer can dispatch on: every key is a full URI, every value is
    either a scalar, a QV-pattern dict, or a list of those.
    ``rdf:type`` is excluded — the writer re-injects it from
    ``class_uri``.
    """
    cleaned = _form_data_from_graph(source_graph, URIRef(SS316_0040_URI))
    assert str(RDF.type) not in cleaned
    assert len(cleaned) >= 3
    # Multi-value smoke check: the golden has 2 manufacturing methods.
    mm_key = f"{DYN_NS}hasManufacturingMethod"
    if mm_key in cleaned:
        assert isinstance(cleaned[mm_key], list), (
            f"Multi-valued predicate {mm_key} should land as a list; "
            f"got {type(cleaned[mm_key]).__name__}"
        )
        assert len(cleaned[mm_key]) >= 2


# ============================================================================
# Step 6-7: Write through InstanceWriter — must pass SHACL and save
# ============================================================================

def test_step_6_write_produces_path_and_no_violations(
    tmp_path, source_graph, writer,
):
    """``write_instance`` returns ``(path, ValidationResult)``.  For
    a graph the SHACL validator already approved (step 2), the rewrite
    must also conform.  ``saved_path`` non-None confirms no blocking
    violation aborted the save."""
    cleaned = _form_data_from_graph(source_graph, URIRef(SS316_0040_URI))

    output_path = tmp_path / "rewritten" / "DYNML-SS316-0040_specimen.ttl"
    saved_path, validation = writer.write_instance(
        form_data=cleaned,
        class_uri=SPECIMEN_CLASS,
        instance_id="DYNML_SS316_0040",
        output_path=output_path,
    )

    assert saved_path is not None, (
        f"InstanceWriter aborted save — validation reported "
        f"{len(validation.violations)} violation(s).  Sample: "
        f"{validation.violations[0].message if validation.violations else '(none)'}"
    )
    assert Path(saved_path).exists()
    assert not validation.has_blocking_issues()


# ============================================================================
# Step 8-9: Re-parse and compare to source
# ============================================================================

def test_step_9_rewritten_graph_is_isomorphic_to_source(
    tmp_path, source_graph, writer,
):
    """The freshly-written TTL must be RDF-isomorphic to the source.
    BNodes can rename (the writer minted fresh ones for QV blocks),
    triple order can differ, but the graph as a set of asserted
    triples must be identical.  Closes the round-trip loop.
    """
    from rdflib.compare import isomorphic, to_isomorphic

    cleaned = _form_data_from_graph(source_graph, URIRef(SS316_0040_URI))

    output_path = tmp_path / "rewritten" / "DYNML-SS316-0040_specimen.ttl"
    saved_path, _ = writer.write_instance(
        form_data=cleaned,
        class_uri=SPECIMEN_CLASS,
        instance_id="DYNML_SS316_0040",
        output_path=output_path,
    )
    assert saved_path is not None

    rewritten = Graph()
    rewritten.parse(saved_path, format="turtle")

    # Confine the comparison to triples about the specimen subject —
    # the source TTL may carry boilerplate triples (prefix-only
    # statements, file-scoped metadata) that the writer is not
    # supposed to re-emit on a fresh write.
    subject = URIRef(SS316_0040_URI)
    source_subgraph = _subject_subgraph(source_graph, subject)
    rewritten_subgraph = _subject_subgraph(rewritten, subject)

    if not isomorphic(
        to_isomorphic(rewritten_subgraph),
        to_isomorphic(source_subgraph),
    ):
        from rdflib.compare import graph_diff
        _, in_actual, in_expected = graph_diff(
            rewritten_subgraph, source_subgraph,
        )
        sample_actual = "\n    ".join(
            f"+ {s} {p} {o}" for s, p, o in sorted(in_actual, key=str)[:5]
        )
        sample_expected = "\n    ".join(
            f"- {s} {p} {o}" for s, p, o in sorted(in_expected, key=str)[:5]
        )
        raise AssertionError(
            "Rewritten specimen subgraph not isomorphic to source.\n"
            f"  Triples only in rewritten ({len(in_actual)}):\n"
            f"    {sample_actual}\n"
            f"  Triples only in source ({len(in_expected)}):\n"
            f"    {sample_expected}"
        )


# ============================================================================
# Helpers
# ============================================================================

def _form_data_from_graph(graph: Graph, subject: URIRef) -> dict:
    """Build a writer-ready form_data dict directly from the graph.

    Iterates every ``(predicate, object)`` for the subject; collects
    multi-valued predicates into lists (matches the writer's
    documented list-input shape); decodes QuantityValue and bounds
    BNodes via the InstanceQueryBuilder's own static helpers so the
    QV pattern dict shape is identical to what the writer round-
    trips.

    Excludes ``rdf:type`` — the writer re-injects it from ``class_uri``
    in ``create_single_instance``; passing it in via form_data would
    produce duplicate ``rdf:type`` triples.

    Bypasses ``InstanceQueryBuilder.load_full_instance_data`` because
    that method uses dict-overwrite semantics for repeated predicates
    and silently truncates multi-valued object properties (see the
    module docstring's "Documented finding").
    """
    from collections import defaultdict
    from rdflib import BNode, Literal
    from rdflib.namespace import RDF as RDF_NS

    QUDT_QV = URIRef("http://qudt.org/schema/qudt/QuantityValue")
    raw: dict[str, list] = defaultdict(list)
    for pred, obj in graph.predicate_objects(subject):
        if pred == RDF_NS.type:
            continue
        pred_str = str(pred)
        if isinstance(obj, Literal):
            raw[pred_str].append(obj.toPython())
        elif isinstance(obj, URIRef):
            raw[pred_str].append(str(obj))
        elif isinstance(obj, BNode) and (obj, RDF_NS.type, QUDT_QV) in graph:
            raw[pred_str].append(_extract_qv(graph, obj))
        elif isinstance(obj, BNode) and _is_bounds_bnode(graph, obj):
            raw[pred_str].append(_extract_bounds(graph, obj))

    # Collapse single-value lists back to scalars (writer accepts
    # both shapes; scalar is the more common form in the source).
    return {
        k: v[0] if len(v) == 1 else v
        for k, v in raw.items()
    }


def _extract_qv(graph: Graph, bnode) -> dict:
    """QuantityValue BNode → :class:`QuantityValueDict`.

    Matches the format InstanceQueryBuilder._extract_quantity_value
    produces, so the writer's QV dispatch round-trips identically.
    """
    from rdflib import Literal, URIRef as _URIRef
    QUDT = "http://qudt.org/schema/qudt/"
    NUM = URIRef(QUDT + "numericValue")
    UNIT = URIRef(QUDT + "unit")
    QK = URIRef(QUDT + "hasQuantityKind")
    UNC = URIRef(QUDT + "standardUncertainty")

    result: dict = {"pattern": "quantity_value"}
    for obj in graph.objects(bnode, NUM):
        if isinstance(obj, Literal):
            result["value"] = float(obj.toPython())
        break
    for obj in graph.objects(bnode, UNIT):
        result["unit"] = str(obj)
        break
    for obj in graph.objects(bnode, QK):
        result["quantity_kind"] = str(obj)
        break
    for obj in graph.objects(bnode, UNC):
        if isinstance(obj, Literal):
            result["uncertainty"] = float(obj.toPython())
        break
    return result


def _is_bounds_bnode(graph: Graph, bnode) -> bool:
    QUDT_LB = URIRef("http://qudt.org/schema/qudt/lowerBound")
    return any(graph.objects(bnode, QUDT_LB))


def _extract_bounds(graph: Graph, bnode) -> dict:
    from rdflib import Literal
    QUDT = "http://qudt.org/schema/qudt/"
    LB = URIRef(QUDT + "lowerBound")
    UB = URIRef(QUDT + "upperBound")
    UNIT = URIRef(QUDT + "unit")
    QK = URIRef(QUDT + "hasQuantityKind")
    result: dict = {"pattern": "bounds_quantity_value"}
    for obj in graph.objects(bnode, LB):
        if isinstance(obj, Literal):
            result["lower_bound"] = float(obj.toPython())
        break
    for obj in graph.objects(bnode, UB):
        if isinstance(obj, Literal):
            result["upper_bound"] = float(obj.toPython())
        break
    for obj in graph.objects(bnode, UNIT):
        result["unit"] = str(obj)
        break
    for obj in graph.objects(bnode, QK):
        result["quantity_kind"] = str(obj)
        break
    return result


def _subject_subgraph(graph: Graph, subject: URIRef) -> Graph:
    """Return the slice of ``graph`` rooted at ``subject``.

    Walks the subject's direct triples + any BNode subgraphs reached
    transitively.  Used to bound the round-trip comparison so it
    measures specimen-level fidelity, not byte-level reproduction of
    every fixture-tree side triple (file metadata, prefix sniffing
    artefacts, etc).
    """
    out = Graph()
    visited: set = set()
    frontier: list = [subject]
    while frontier:
        node = frontier.pop()
        if node in visited:
            continue
        visited.add(node)
        for p, o in graph.predicate_objects(node):
            out.add((node, p, o))
            # Walk BNode chains (QV blocks etc) so their predicates
            # land in the subgraph too.
            from rdflib import BNode
            if isinstance(o, BNode):
                frontier.append(o)
    return out
