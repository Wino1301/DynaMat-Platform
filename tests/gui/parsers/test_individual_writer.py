"""Unit tests for dynamat.gui.parsers.individual_writer.

IndividualWriter persists catalog ``owl:NamedIndividual`` entries
(materials, users, equipment, pulse shapers, ...) to shared TTL files
in append/update/delete mode. Diverges from InstanceWriter in that:
catalog files accumulate many individuals per file, blank form values
are silently skipped (instead of cleared), and writes refuse to
overwrite existing URIs.

Tests use the real session-scoped ``ontology_manager`` (its namespace
manager + graph back the URI resolution and unit-fallback paths) and
``tmp_path`` for output files.

Validates that:
- ``write_individual`` creates a fresh TTL file when missing,
  appends to an existing one, raises ``ValueError`` on URI collision,
  and skips blank form fields (None / empty string).
- ``write_individual`` tags every entry as both ``owl:NamedIndividual``
  AND the caller-supplied class URI.
- ``update_individual`` replaces every non-type triple while preserving
  rdf:type; raises ``FileNotFoundError`` when the file is missing.
- ``update_individual`` purges nested BNodes (no orphan QV sub-triples
  survive a property replacement).
- ``delete_individual`` returns True when the URI was found and
  removed, False when absent, and raises ``FileNotFoundError`` when
  the file is missing.
- Deletions purge nested BNodes alongside the subject triples.
- ``read_individual_data`` reads a bounds card's corridors into the
  ``'bounds'`` dict (``unit:UNITLESS`` on a dimensionless corridor).
- ``read_individual_data`` reads a point ``qudt:QuantityValue`` BNode
  into a ``'quantity_value'`` dict with a single ``unit`` key (no
  ``reference_unit`` duplicate).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import BNode, Graph, Namespace, URIRef
from rdflib.namespace import OWL, RDF

from dynamat.gui.parsers.individual_writer import IndividualWriter


# ============================================================================
# Namespaces + helpers
# ============================================================================

DYN_NS = "https://dynamat.utep.edu/ontology#"
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")


def _qv_dict(value, unit, qkind):
    return {"value": value, "unit": unit, "quantity_kind": qkind}


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def writer(ontology_manager) -> IndividualWriter:
    return IndividualWriter(ontology_manager)


@pytest.fixture
def catalog_path(tmp_path) -> Path:
    """A clean tmp path for the catalog TTL (file does not exist yet)."""
    return tmp_path / "user_individuals.ttl"


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_stores_ontology_manager(self, ontology_manager):
        w = IndividualWriter(ontology_manager)
        assert w.ontology_manager is ontology_manager

    def test_attaches_namespace_manager(self, ontology_manager):
        w = IndividualWriter(ontology_manager)
        assert w.ns_manager is ontology_manager.namespace_manager


# ============================================================================
# write_individual — fresh file + append + collision
# ============================================================================

class TestWriteIndividualFreshFile:

    def test_writes_new_file_when_missing(self, writer, catalog_path):
        assert not catalog_path.exists()
        path = writer.write_individual(
            "dyn:User",
            "dyn:User_Tester",
            {"dyn:hasName": "Tester"},
            catalog_path,
        )
        assert path == catalog_path
        assert catalog_path.exists()

    def test_creates_missing_parent_dirs(self, writer, tmp_path):
        nested = tmp_path / "nested" / "deeper" / "catalog.ttl"
        writer.write_individual(
            "dyn:User", "dyn:User_X", {"dyn:hasName": "X"}, nested,
        )
        assert nested.exists()

    def test_tags_as_named_individual(self, writer, catalog_path):
        writer.write_individual(
            "dyn:User", "dyn:User_T", {"dyn:hasName": "T"}, catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        subj = URIRef(DYN_NS + "User_T")
        assert (subj, RDF.type, OWL.NamedIndividual) in g

    def test_tags_with_caller_class_uri(self, writer, catalog_path):
        writer.write_individual(
            "dyn:User", "dyn:User_T", {"dyn:hasName": "T"}, catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        subj = URIRef(DYN_NS + "User_T")
        assert (subj, RDF.type, URIRef(DYN_NS + "User")) in g


class TestWriteIndividualAppend:

    def test_appends_to_existing_file(self, writer, catalog_path):
        writer.write_individual(
            "dyn:User", "dyn:User_A", {"dyn:hasName": "A"}, catalog_path,
        )
        writer.write_individual(
            "dyn:User", "dyn:User_B", {"dyn:hasName": "B"}, catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        named = list(g.subjects(RDF.type, OWL.NamedIndividual))
        assert len(named) == 2

    def test_existing_entries_preserved_on_append(self, writer, catalog_path):
        writer.write_individual(
            "dyn:User", "dyn:User_A", {"dyn:hasName": "Alice"}, catalog_path,
        )
        writer.write_individual(
            "dyn:User", "dyn:User_B", {"dyn:hasName": "Bob"}, catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        # Alice's name still on her individual
        alice_name = list(g.objects(
            URIRef(DYN_NS + "User_A"), URIRef(DYN_NS + "hasName"),
        ))
        assert len(alice_name) == 1
        assert str(alice_name[0]) == "Alice"


class TestWriteIndividualCollision:

    def test_duplicate_uri_raises_value_error(self, writer, catalog_path):
        writer.write_individual(
            "dyn:User", "dyn:User_Dup", {"dyn:hasName": "V1"}, catalog_path,
        )
        with pytest.raises(ValueError, match="already exists"):
            writer.write_individual(
                "dyn:User", "dyn:User_Dup", {"dyn:hasName": "V2"}, catalog_path,
            )

    def test_duplicate_does_not_pollute_file(self, writer, catalog_path):
        """The collision raises BEFORE the merge — original file content
        must be untouched."""
        writer.write_individual(
            "dyn:User", "dyn:User_Dup", {"dyn:hasName": "V1"}, catalog_path,
        )
        before_bytes = catalog_path.read_bytes()
        with pytest.raises(ValueError):
            writer.write_individual(
                "dyn:User", "dyn:User_Dup", {"dyn:hasName": "V2"}, catalog_path,
            )
        after_bytes = catalog_path.read_bytes()
        assert before_bytes == after_bytes


# ============================================================================
# write_individual — append-mode blank-skipping convention
# ============================================================================

class TestWriteIndividualBlankSkipping:
    """Catalog rows are hand-curated; partially-filled forms are the
    norm. Blank fields must NOT be emitted as empty literals (which
    would clutter the TTL and confuse downstream readers)."""

    def test_none_value_skipped(self, writer, catalog_path):
        writer.write_individual(
            "dyn:User", "dyn:User_BL1",
            {"dyn:hasName": "Bob", "dyn:hasEmail": None},
            catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        emails = list(g.objects(
            URIRef(DYN_NS + "User_BL1"), URIRef(DYN_NS + "hasEmail"),
        ))
        assert emails == []

    def test_empty_string_skipped(self, writer, catalog_path):
        writer.write_individual(
            "dyn:User", "dyn:User_BL2",
            {"dyn:hasName": "Bob", "dyn:hasEmail": ""},
            catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        emails = list(g.objects(
            URIRef(DYN_NS + "User_BL2"), URIRef(DYN_NS + "hasEmail"),
        ))
        assert emails == []

    def test_present_field_still_written(self, writer, catalog_path):
        """Skipping blanks must NOT affect non-blank fields on the same form."""
        writer.write_individual(
            "dyn:User", "dyn:User_BL3",
            {"dyn:hasName": "Bob", "dyn:hasEmail": None},
            catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        names = list(g.objects(
            URIRef(DYN_NS + "User_BL3"), URIRef(DYN_NS + "hasName"),
        ))
        assert len(names) == 1
        assert str(names[0]) == "Bob"


# ============================================================================
# write_individual — measurement-dict QV routing
# ============================================================================

class TestWriteIndividualMeasurementDict:

    def test_qv_dict_creates_bnode(self, writer, catalog_path):
        """Catalog individuals (e.g. materials) carry measurement values
        as QV BNodes via the same add_value_to_graph dispatch."""
        writer.write_individual(
            "dyn:Material", "dyn:Material_Test",
            {"dyn:hasDensity": _qv_dict(2700.0, "unit:KiloGM-PER-M3", "qkdv:Density")},
            catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        density_objs = list(g.objects(
            URIRef(DYN_NS + "Material_Test"), URIRef(DYN_NS + "hasDensity"),
        ))
        assert len(density_objs) == 1
        assert isinstance(density_objs[0], BNode)


# ============================================================================
# update_individual — replace + recursive BNode purge
# ============================================================================

class TestUpdateIndividual:

    def test_raises_when_file_missing(self, writer, tmp_path):
        nonexistent = tmp_path / "absent.ttl"
        with pytest.raises(FileNotFoundError):
            writer.update_individual(
                "dyn:User_X", {"dyn:hasName": "Y"}, nonexistent,
            )

    def test_replaces_non_type_properties(self, writer, catalog_path):
        writer.write_individual(
            "dyn:User", "dyn:User_UPD1",
            {"dyn:hasName": "OldName", "dyn:hasEmail": "old@example.com"},
            catalog_path,
        )
        writer.update_individual(
            "dyn:User_UPD1",
            {"dyn:hasName": "NewName", "dyn:hasEmail": "new@example.com"},
            catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        subj = URIRef(DYN_NS + "User_UPD1")
        names = list(g.objects(subj, URIRef(DYN_NS + "hasName")))
        emails = list(g.objects(subj, URIRef(DYN_NS + "hasEmail")))
        assert len(names) == 1 and str(names[0]) == "NewName"
        assert len(emails) == 1 and str(emails[0]) == "new@example.com"

    def test_preserves_rdf_type_triples(self, writer, catalog_path):
        """rdf:type triples (NamedIndividual + class) are kept across
        the update. Other triples are wiped."""
        writer.write_individual(
            "dyn:User", "dyn:User_UPD2", {"dyn:hasName": "A"}, catalog_path,
        )
        writer.update_individual(
            "dyn:User_UPD2", {"dyn:hasName": "B"}, catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        subj = URIRef(DYN_NS + "User_UPD2")
        types = list(g.objects(subj, RDF.type))
        # Both NamedIndividual and User type triples must survive
        assert OWL.NamedIndividual in types
        assert URIRef(DYN_NS + "User") in types

    def test_update_purges_old_qv_bnode(self, writer, catalog_path):
        """An updated QV property must NOT leave the old QV BNode's
        sub-triples orphaned in the graph. After update, exactly ONE QV
        BNode survives (the new one), and its numeric value differs from
        the one before update.

        Note: values are unit-normalised on write per
        ``create_quantity_value`` — we assert the change in value, not
        a specific number, so this test stays focused on the purge
        contract rather than the unit-conversion details (which are
        pinned by test_rdf_core)."""
        writer.write_individual(
            "dyn:Material", "dyn:Material_UPD",
            {"dyn:hasDensity": _qv_dict(2700.0, "unit:KiloGM-PER-M3", "qkdv:Density")},
            catalog_path,
        )
        # Verify exactly one QV BNode before update
        g_before = Graph()
        g_before.parse(catalog_path, format="turtle")
        before_qv = list(g_before.subjects(QUDT.numericValue, None))
        assert len(before_qv) == 1
        before_value = float(next(g_before.objects(before_qv[0], QUDT.numericValue)))

        writer.update_individual(
            "dyn:Material_UPD",
            {"dyn:hasDensity": _qv_dict(2800.0, "unit:KiloGM-PER-M3", "qkdv:Density")},
            catalog_path,
        )
        g_after = Graph()
        g_after.parse(catalog_path, format="turtle")
        after_qv = list(g_after.subjects(QUDT.numericValue, None))
        # Still exactly one QV BNode (old purged, new added — purge contract)
        assert len(after_qv) == 1
        after_value = float(next(g_after.objects(after_qv[0], QUDT.numericValue)))
        # The new value differs from the old — confirms the replacement happened
        assert after_value != before_value

    def test_update_skips_blank_fields(self, writer, catalog_path):
        """Same blank-skipping convention as write_individual: None /
        empty form fields are not emitted (and don't clear the old
        triple — they just don't add anything)."""
        writer.write_individual(
            "dyn:User", "dyn:User_UPD3",
            {"dyn:hasName": "Original"}, catalog_path,
        )
        writer.update_individual(
            "dyn:User_UPD3",
            # hasName explicitly set; hasEmail blank → skipped, not cleared
            {"dyn:hasName": "Updated", "dyn:hasEmail": None},
            catalog_path,
        )
        g = Graph()
        g.parse(catalog_path, format="turtle")
        subj = URIRef(DYN_NS + "User_UPD3")
        names = list(g.objects(subj, URIRef(DYN_NS + "hasName")))
        assert len(names) == 1 and str(names[0]) == "Updated"


# ============================================================================
# delete_individual
# ============================================================================

class TestDeleteIndividual:

    def test_raises_when_file_missing(self, writer, tmp_path):
        nonexistent = tmp_path / "absent.ttl"
        with pytest.raises(FileNotFoundError):
            writer.delete_individual("dyn:User_X", nonexistent)

    def test_returns_true_when_found_and_removed(self, writer, catalog_path):
        writer.write_individual(
            "dyn:User", "dyn:User_DEL1", {"dyn:hasName": "X"}, catalog_path,
        )
        result = writer.delete_individual("dyn:User_DEL1", catalog_path)
        assert result is True
        # Triples actually gone
        g = Graph()
        g.parse(catalog_path, format="turtle")
        subj = URIRef(DYN_NS + "User_DEL1")
        assert list(g.triples((subj, None, None))) == []

    def test_returns_false_when_absent_in_file(self, writer, catalog_path):
        """File exists, but the individual isn't in it → False, no write."""
        writer.write_individual(
            "dyn:User", "dyn:User_X", {"dyn:hasName": "X"}, catalog_path,
        )
        result = writer.delete_individual("dyn:User_NotThere", catalog_path)
        assert result is False

    def test_delete_purges_nested_qv_bnodes(self, writer, catalog_path):
        """Deleting a material with a QV BNode must remove the BNode's
        own triples too — otherwise orphan numericValue / unit triples
        remain pointing at a nonexistent subject."""
        writer.write_individual(
            "dyn:Material", "dyn:Material_DEL",
            {"dyn:hasDensity": _qv_dict(2700.0, "unit:KiloGM-PER-M3", "qkdv:Density")},
            catalog_path,
        )
        writer.delete_individual("dyn:Material_DEL", catalog_path)
        g = Graph()
        g.parse(catalog_path, format="turtle")
        orphan_qv = list(g.subjects(QUDT.numericValue, None))
        assert orphan_qv == []

    def test_other_individuals_untouched(self, writer, catalog_path):
        writer.write_individual(
            "dyn:User", "dyn:User_KEEP", {"dyn:hasName": "Keep"}, catalog_path,
        )
        writer.write_individual(
            "dyn:User", "dyn:User_DROP", {"dyn:hasName": "Drop"}, catalog_path,
        )
        writer.delete_individual("dyn:User_DROP", catalog_path)
        g = Graph()
        g.parse(catalog_path, format="turtle")
        keep_triples = list(g.triples(
            (URIRef(DYN_NS + "User_KEEP"), None, None),
        ))
        assert len(keep_triples) > 0
        drop_triples = list(g.triples(
            (URIRef(DYN_NS + "User_DROP"), None, None),
        ))
        assert drop_triples == []


# ============================================================================
# read_individual_data — bounds BNodes
# ============================================================================

class TestReadIndividualDataBounds:
    """The load-existing flow reads a shipped ``dyn:JCParameterBounds`` card
    through the shared ``quantity_helpers.extract_bounds_dict`` reader."""

    def test_bounds_card_reads_into_corridor_dicts(self, writer):
        data = writer.read_individual_data(DYN_NS + "MetalJCBounds")
        dimensioned = data[DYN_NS + "hasJCYieldStrength"]
        assert dimensioned["pattern"] == "bounds"
        assert (dimensioned["lower_bound"], dimensioned["upper_bound"]) == (30.0, 2000.0)
        assert dimensioned["unit"] == str(UNIT.MegaPA)
        dimensionless = data[DYN_NS + "hasJCHardeningExponent"]
        assert dimensionless == {
            "pattern": "bounds", "lower_bound": 0.01, "upper_bound": 1.0,
            "unit": str(UNIT.UNITLESS),
            "quantity_kind": "http://qudt.org/vocab/quantitykind/DimensionlessRatio",
            "role": "Specified",
        }


# ============================================================================
# read_individual_data — point QuantityValue BNodes
# ============================================================================

class TestReadIndividualDataQuantityValue:
    """A shipped catalog QV BNode reads through the shared
    ``quantity_helpers.extract_measurement_dict`` reader."""

    def test_quantity_value_reads_into_measurement_dict(self, writer):
        data = writer.read_individual_data(DYN_NS + "JohnsonCook_Al6061")
        density = data[DYN_NS + "hasDensity"]
        assert density == {
            "pattern": "quantity_value",
            "value": 2700.0,
            "unit": str(UNIT["KiloGM-PER-M3"]),
            "quantity_kind": str(QKDV.Density),
            "role": "Measured",
        }
        assert "reference_unit" not in density

    def test_reads_through_the_shared_reader(self):
        """Single source: the catalog load-existing flow reads both BNode
        shapes through the ontology-layer reader, not a private copy
        (moved here from test_quantity_helpers)."""
        from dynamat.gui.parsers import individual_writer
        from dynamat.ontology.query import quantity_helpers

        assert individual_writer.extract_measurement_dict is (
            quantity_helpers.extract_measurement_dict
        )
        assert not hasattr(individual_writer.IndividualWriter, "_extract_quantity_value")
        assert not hasattr(individual_writer.IndividualWriter, "_extract_bounds")
