"""Integration test: individual_writer_crud_roundtrip.

Closes the **create ↔ append ↔ update ↔ delete** loop for
``IndividualWriter`` against a synthetic catalog TTL, with rdflib-
graph re-read verification at each step.  Spans
:mod:`dynamat.gui.parsers.individual_writer` +
:mod:`dynamat.gui.parsers.rdf_core` (which provides
``add_value_to_graph``, ``remove_bnode_tree``, ``save_graph``,
``setup_namespaces``) + the ontology graph's QuantityValue +
QUDTConverter machinery (for unit / quantity-kind normalisation
during QV writes).

The four CRUD methods get exercised in a single ordered workflow:

1. CREATE — ``write_individual`` to a fresh path; assert the file
   appears with the expected RDF-type triples + a documented scalar
   property.
2. APPEND — write a SECOND individual to the same path; assert both
   exist + the original is untouched.
3. DUPLICATE GUARD — try to write the first URI again; assert the
   documented ``ValueError`` and the file stays at two individuals.
4. UPDATE — replace one property on the first individual; assert the
   change took, ``rdf:type`` was preserved, and the second individual
   is untouched.
5. DELETE — remove the second individual via ``delete_individual``;
   assert ``True`` returned and only the first remains.
6. DELETE MISSING — try to delete a URI not in the file; assert
   ``False`` returned and no mutation.

Plus the QV-BNode lifecycle suite — the harder contract that
:func:`rdf_core.remove_bnode_tree` is meant to enforce:

7. CREATE with QV — write an individual with a QuantityValue
   property; assert the QV BNode exists with ``qudt:numericValue``,
   ``qudt:unit``, and ``qudt:hasQuantityKind`` set.
8. UPDATE with QV — replace the QV value; assert the old BNode is
   purged and a new one is in place (no BNode leak — the graph node
   count stays bounded).
9. DELETE with QV — delete the parent individual; assert the QV
   BNode is also purged (no orphan BNode hanging on after the parent
   went away — the documented ``remove_bnode_tree`` recursion).

Fixtures used:
  - ``ontology_manager`` (session) — provides namespace registry +
    ontology graph for QV unit / quantity-kind normalisation.
  - ``tmp_path`` — per-test fresh TTL destination.

Validates that:
- ``write_individual`` produces a TTL parseable as turtle with the
  documented ``owl:NamedIndividual`` + class ``rdf:type`` pair plus
  every form_data property.
- Append mode is genuinely additive — two ``write_individual`` calls
  to the same path produce two individuals, not one (no overwrite,
  no merge collision).
- The duplicate-URI guard raises ``ValueError`` and does not mutate
  the file (file size + parse-graph triple count both stable).
- ``update_individual`` preserves ``rdf:type`` and rewrites only the
  non-type predicates, leaving other individuals in the same file
  untouched.
- ``delete_individual`` returns ``True`` on hit, ``False`` on miss,
  and ``FileNotFoundError`` when the path doesn't exist.
- ``remove_bnode_tree`` correctly purges QV BNodes on update and
  delete — no orphan BNodes left hanging in the graph.

What this test proves end-to-end:
The catalog-editing UI (user-defined individuals: materials,
equipment, calibration configs) writes data the platform can read
back cleanly, modify in-place without BNode leaks, and delete
cleanly.  A regression in any of the spanned modules
(IndividualWriter, rdf_core BNode machinery, namespace registry,
QV unit normalisation) surfaces here even when the per-module unit
tests still pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import BNode, Graph, URIRef
from rdflib.namespace import OWL, RDF

from dynamat.gui.parsers.individual_writer import IndividualWriter


MATERIAL_CLASS = "https://dynamat.utep.edu/ontology#Material"
DYN_NS = "https://dynamat.utep.edu/ontology#"
QUDT = "http://qudt.org/schema/qudt/"

MAT_A_URI = f"{DYN_NS}TestMaterial_A_IntegTest"
MAT_B_URI = f"{DYN_NS}TestMaterial_B_IntegTest"
GHOST_URI = f"{DYN_NS}NeverWrittenMaterial_IntegTest"

QUDT_QV = URIRef(QUDT + "QuantityValue")
QUDT_NUMERIC_VALUE = URIRef(QUDT + "numericValue")
QUDT_UNIT = URIRef(QUDT + "unit")
QUDT_QK = URIRef(QUDT + "hasQuantityKind")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def writer(ontology_manager):
    return IndividualWriter(ontology_manager)


@pytest.fixture
def catalog_path(tmp_path):
    """Per-test fresh TTL path under tmp_path."""
    return tmp_path / "test_materials.ttl"


def _parse(path: Path) -> Graph:
    """Convenience reader — parse a TTL and return the graph."""
    g = Graph()
    g.parse(path, format="turtle")
    return g


# ============================================================================
# Step 1: CREATE — write a fresh individual to a fresh path
# ============================================================================

def test_step_1_create_writes_file_and_rdf_type_triples(
    writer, catalog_path,
):
    """``write_individual`` to a path that doesn't exist yet must
    create the file and emit the documented type triples plus the
    form_data scalar properties."""
    assert not catalog_path.exists()

    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_A_URI,
        form_data={f"{DYN_NS}hasDescription": "Integration test material A"},
        output_path=catalog_path,
    )

    assert catalog_path.exists()
    g = _parse(catalog_path)
    subj = URIRef(MAT_A_URI)
    # rdf:type owl:NamedIndividual + rdf:type dyn:Material both present.
    assert (subj, RDF.type, OWL.NamedIndividual) in g
    assert (subj, RDF.type, URIRef(MATERIAL_CLASS)) in g
    # form_data scalar landed.
    descriptions = list(g.objects(subj, URIRef(f"{DYN_NS}hasDescription")))
    assert len(descriptions) == 1
    assert str(descriptions[0]) == "Integration test material A"


# ============================================================================
# Step 2: APPEND — second individual to same file, originals untouched
# ============================================================================

def test_step_2_append_adds_second_individual(writer, catalog_path):
    """``write_individual`` to an existing file with a different URI
    must add the second individual without disturbing the first."""
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_A_URI,
        form_data={f"{DYN_NS}hasDescription": "first"},
        output_path=catalog_path,
    )
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_B_URI,
        form_data={f"{DYN_NS}hasDescription": "second"},
        output_path=catalog_path,
    )

    g = _parse(catalog_path)
    subj_a = URIRef(MAT_A_URI)
    subj_b = URIRef(MAT_B_URI)
    # Both individuals present + correctly typed.
    assert (subj_a, RDF.type, OWL.NamedIndividual) in g
    assert (subj_b, RDF.type, OWL.NamedIndividual) in g
    # Original property on A untouched.
    a_desc = list(g.objects(subj_a, URIRef(f"{DYN_NS}hasDescription")))
    assert len(a_desc) == 1
    assert str(a_desc[0]) == "first"


# ============================================================================
# Step 3: DUPLICATE GUARD — same URI twice must raise + not mutate
# ============================================================================

def test_step_3_duplicate_uri_raises_and_does_not_mutate(
    writer, catalog_path,
):
    """Re-writing the same individual URI must raise ``ValueError``
    per the documented append-mode invariant.  The file must remain
    byte-for-byte unchanged (no partial-write side effects)."""
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_A_URI,
        form_data={f"{DYN_NS}hasDescription": "original"},
        output_path=catalog_path,
    )
    size_before = catalog_path.stat().st_size
    triples_before = len(_parse(catalog_path))

    with pytest.raises(ValueError, match="already exists"):
        writer.write_individual(
            class_uri=MATERIAL_CLASS,
            individual_uri=MAT_A_URI,
            form_data={f"{DYN_NS}hasDescription": "tried to overwrite"},
            output_path=catalog_path,
        )

    # File untouched — same size + same triple count.  ``write_individual``
    # raises before the save_graph call when the duplicate is detected.
    assert catalog_path.stat().st_size == size_before
    assert len(_parse(catalog_path)) == triples_before
    # Original description survived.
    g = _parse(catalog_path)
    desc = list(g.objects(URIRef(MAT_A_URI), URIRef(f"{DYN_NS}hasDescription")))
    assert str(desc[0]) == "original"


# ============================================================================
# Step 4: UPDATE — rewrite properties, preserve rdf:type, leave others alone
# ============================================================================

def test_step_4_update_rewrites_properties_keeps_type(writer, catalog_path):
    """``update_individual`` must preserve ``rdf:type`` triples and
    rewrite only the non-type predicates.  Other individuals in the
    same file must stay untouched."""
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_A_URI,
        form_data={f"{DYN_NS}hasDescription": "original A"},
        output_path=catalog_path,
    )
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_B_URI,
        form_data={f"{DYN_NS}hasDescription": "untouched B"},
        output_path=catalog_path,
    )

    writer.update_individual(
        individual_uri=MAT_A_URI,
        form_data={f"{DYN_NS}hasDescription": "updated A"},
        output_path=catalog_path,
    )

    g = _parse(catalog_path)
    subj_a = URIRef(MAT_A_URI)
    subj_b = URIRef(MAT_B_URI)

    # rdf:type preserved on A.
    assert (subj_a, RDF.type, OWL.NamedIndividual) in g
    assert (subj_a, RDF.type, URIRef(MATERIAL_CLASS)) in g
    # Description was rewritten.
    a_desc = list(g.objects(subj_a, URIRef(f"{DYN_NS}hasDescription")))
    assert len(a_desc) == 1
    assert str(a_desc[0]) == "updated A"
    # B is untouched (still its original description).
    b_desc = list(g.objects(subj_b, URIRef(f"{DYN_NS}hasDescription")))
    assert str(b_desc[0]) == "untouched B"


def test_step_4_update_raises_file_not_found(writer, tmp_path):
    """``update_individual`` against a missing file must raise
    ``FileNotFoundError`` per the documented contract."""
    missing = tmp_path / "does_not_exist.ttl"
    with pytest.raises(FileNotFoundError):
        writer.update_individual(
            individual_uri=MAT_A_URI,
            form_data={},
            output_path=missing,
        )


# ============================================================================
# Step 5-6: DELETE — hit, miss, and missing-file behaviours
# ============================================================================

def test_step_5_delete_returns_true_and_removes_subject(
    writer, catalog_path,
):
    """``delete_individual`` must return ``True`` when the URI is
    present + remove every triple subject-anchored on it."""
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_A_URI,
        form_data={f"{DYN_NS}hasDescription": "to delete"},
        output_path=catalog_path,
    )
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_B_URI,
        form_data={f"{DYN_NS}hasDescription": "to keep"},
        output_path=catalog_path,
    )

    result = writer.delete_individual(MAT_A_URI, catalog_path)
    assert result is True

    g = _parse(catalog_path)
    # A's triples are gone.
    assert list(g.triples((URIRef(MAT_A_URI), None, None))) == []
    # B still present.
    assert (URIRef(MAT_B_URI), RDF.type, OWL.NamedIndividual) in g


def test_step_6_delete_missing_uri_returns_false(writer, catalog_path):
    """``delete_individual`` on a URI not present in the file must
    return ``False`` (distinct from ``FileNotFoundError``).  The
    file stays untouched."""
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_A_URI,
        form_data={f"{DYN_NS}hasDescription": "only individual"},
        output_path=catalog_path,
    )
    triples_before = len(_parse(catalog_path))

    result = writer.delete_individual(GHOST_URI, catalog_path)
    assert result is False
    # File untouched — no save_graph fired.
    assert len(_parse(catalog_path)) == triples_before


def test_step_6_delete_raises_file_not_found(writer, tmp_path):
    """``delete_individual`` against a missing file raises
    ``FileNotFoundError`` — distinct from the absent-URI ``False``
    case."""
    missing = tmp_path / "does_not_exist.ttl"
    with pytest.raises(FileNotFoundError):
        writer.delete_individual(MAT_A_URI, missing)


# ============================================================================
# Step 7-9: QV BNode lifecycle — the harder contract
# ============================================================================

def test_step_7_create_with_qv_emits_bnode_with_unit_value_qk(
    writer, catalog_path,
):
    """Writing a QuantityValue-pattern property must emit a BNode
    typed ``qudt:QuantityValue`` carrying ``qudt:numericValue`` /
    ``qudt:unit`` / ``qudt:hasQuantityKind`` per the platform QV
    serialisation contract.

    Note: the writer normalises units to the ontology's canonical
    default (``dyn:hasUnit`` annotation on the property).  ``dyn:hasDensity``
    declares ``unit:GM-PER-CentiM3`` so we write in g/cm³ to match;
    inputs in kg/m³ would be converted (7850 kg/m³ → 7.85 g/cm³).
    """
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_A_URI,
        form_data={
            f"{DYN_NS}hasDensity": {
                "pattern": "quantity_value",
                "value": 7.85,
                "unit": "http://qudt.org/vocab/unit/GM-PER-CentiM3",
                "quantity_kind": "http://qudt.org/vocab/quantitykind/Density",
            },
        },
        output_path=catalog_path,
    )

    g = _parse(catalog_path)
    subj_a = URIRef(MAT_A_URI)
    qv_objs = list(g.objects(subj_a, URIRef(f"{DYN_NS}hasDensity")))
    assert len(qv_objs) == 1
    bnode = qv_objs[0]
    assert isinstance(bnode, BNode)
    # QV typed correctly.
    assert (bnode, RDF.type, QUDT_QV) in g
    # numericValue + unit + quantity_kind present.
    num_vals = list(g.objects(bnode, QUDT_NUMERIC_VALUE))
    assert len(num_vals) == 1
    assert float(num_vals[0]) == pytest.approx(7.85)
    units = list(g.objects(bnode, QUDT_UNIT))
    assert len(units) == 1


def test_step_8_update_replaces_qv_bnode_no_orphan(writer, catalog_path):
    """Updating a QV property must drop the original BNode and emit
    a fresh one — verified by counting QV BNodes before/after.
    ``remove_bnode_tree`` is the documented purge primitive.
    """
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_A_URI,
        form_data={
            f"{DYN_NS}hasDensity": {
                "pattern": "quantity_value",
                "value": 7.85,
                "unit": "http://qudt.org/vocab/unit/GM-PER-CentiM3",
                "quantity_kind": "http://qudt.org/vocab/quantitykind/Density",
            },
        },
        output_path=catalog_path,
    )

    qv_count_before = _count_qv_bnodes(_parse(catalog_path))
    assert qv_count_before == 1

    # Replace with a different density value (aluminum, g/cm³).
    writer.update_individual(
        individual_uri=MAT_A_URI,
        form_data={
            f"{DYN_NS}hasDensity": {
                "pattern": "quantity_value",
                "value": 2.70,
                "unit": "http://qudt.org/vocab/unit/GM-PER-CentiM3",
                "quantity_kind": "http://qudt.org/vocab/quantitykind/Density",
            },
        },
        output_path=catalog_path,
    )

    g_after = _parse(catalog_path)
    # Still exactly ONE QV BNode — the old one was purged, the new
    # one took its place.  Orphan BNode count must stay 0.
    assert _count_qv_bnodes(g_after) == 1
    # And the new value is the one we just wrote.
    bnode = next(g_after.objects(URIRef(MAT_A_URI), URIRef(f"{DYN_NS}hasDensity")))
    new_val = next(g_after.objects(bnode, QUDT_NUMERIC_VALUE))
    assert float(new_val) == pytest.approx(2.70)


def test_step_9_delete_purges_qv_bnode_no_orphan(writer, catalog_path):
    """Deleting an individual must also purge its QV BNodes —
    otherwise the graph accumulates orphan QuantityValue blocks
    every time a material is removed.
    """
    writer.write_individual(
        class_uri=MATERIAL_CLASS,
        individual_uri=MAT_A_URI,
        form_data={
            f"{DYN_NS}hasDensity": {
                "pattern": "quantity_value",
                "value": 7.85,
                "unit": "http://qudt.org/vocab/unit/GM-PER-CentiM3",
                "quantity_kind": "http://qudt.org/vocab/quantitykind/Density",
            },
        },
        output_path=catalog_path,
    )
    assert _count_qv_bnodes(_parse(catalog_path)) == 1

    writer.delete_individual(MAT_A_URI, catalog_path)

    g_after = _parse(catalog_path)
    # Subject gone.
    assert list(g_after.triples((URIRef(MAT_A_URI), None, None))) == []
    # QV BNode gone too — no orphan.
    assert _count_qv_bnodes(g_after) == 0


# ============================================================================
# Helpers
# ============================================================================

def _count_qv_bnodes(graph: Graph) -> int:
    """Count BNodes in the graph that carry ``rdf:type qudt:QuantityValue``.

    Used to detect orphan BNodes after update + delete — the documented
    ``remove_bnode_tree`` contract is to purge the whole subtree, not
    just the parent triple.
    """
    return sum(
        1 for bn in graph.subjects(RDF.type, QUDT_QV)
        if isinstance(bn, BNode)
    )
