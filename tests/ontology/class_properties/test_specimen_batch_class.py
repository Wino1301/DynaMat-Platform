"""Shape tests for src/dynamat/ontology/class_properties/specimen_batch_class.ttl.

SpecimenBatchID was opted into the catalog editor 2026-05-23 — the
class already carried ``rdfs:subClassOf dyn:Entity`` +
``gui:allowsUserCreation true`` from the lattice-generation pass, so
the catalog opt-in side was no-op.  Three changes that matter:

1. ``dyn:hasBatchID`` was previously **undeclared** — used in data
   on 4 existing batch fixtures but never given an ``rdf:type`` /
   ``rdfs:domain`` / ``rdfs:range`` triple.  The catalog editor's
   Strategy 2D URI generator needed it surfaced as a form field
   (form-builder discovery is domain-filtered), so the schema entry
   was added in specimen_batch_class.ttl.
2. The 5 manufacturing-parameter QV properties shared with Specimen
   (``hasLayerThickness``, ``hasMachiningTolerance``,
   ``hasMoltenMetalTemperature``, ``hasMoldTemperature``,
   ``hasCastCoolingDuration``) gained ``gui:requiresProvenance true``
   so the source / citation / contributor / created plumbing applies
   on the batch form.  Side-effect: same annotation renders these
   properties as the cousin widget on Specimen forms too — they're
   multi-domained.
3. The 4 batch fixtures migrated to user_data with cleaned-up URIs
   following the new Strategy 2D convention.

Validates that:
- ``dyn:SpecimenBatchID`` carries ``rdfs:subClassOf dyn:Entity`` +
  ``gui:allowsUserCreation true`` (catalog editor pre-conditions —
  regression guards, not new annotations).
- ``dyn:hasBatchID`` is declared with the expected type (datatype +
  functional), domain (``dyn:SpecimenBatchID``), range
  (``xsd:string``), and the Identification form-group annotations.
- The 5 manufacturing-parameter QV properties each carry
  ``gui:requiresProvenance true``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Namespace

DYN = Namespace("https://dynamat.utep.edu/ontology#")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")
OWL = Namespace("http://www.w3.org/2002/07/owl#")
RDF = Namespace("http://www.w3.org/1999/02/22-rdf-syntax-ns#")
RDFS = Namespace("http://www.w3.org/2000/01/rdf-schema#")
XSD = Namespace("http://www.w3.org/2001/XMLSchema#")

BATCH_QV_PROPERTIES = [
    "hasLayerThickness",
    "hasMachiningTolerance",
    "hasMoltenMetalTemperature",
    "hasMoldTemperature",
    "hasCastCoolingDuration",
]


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def merged_graph():
    """Parse core + specimen_batch + specimen class files together."""
    base = Path(__file__).resolve().parents[3] / "src" / "dynamat" / "ontology"
    g = Graph()
    g.parse(str(base / "core" / "DynaMat_core.ttl"), format="turtle")
    g.parse(str(base / "class_properties" / "specimen_batch_class.ttl"),
            format="turtle")
    g.parse(str(base / "class_properties" / "specimen_class.ttl"),
            format="turtle")
    return g


# ============================================================================
# Class-level catalog-editor preconditions
# ============================================================================

class TestSpecimenBatchIDClassAnnotations:
    """Pre-existing annotations needed for catalog-editor surfacing."""

    def test_allows_user_creation_true(self, merged_graph):
        v = merged_graph.value(DYN.SpecimenBatchID, GUI.allowsUserCreation)
        assert v is not None
        assert bool(v) is True

    def test_subclass_of_entity(self, merged_graph):
        parents = set(merged_graph.objects(DYN.SpecimenBatchID, RDFS.subClassOf))
        assert DYN.Entity in parents


# ============================================================================
# hasBatchID schema entry (new 2026-05-23)
# ============================================================================

class TestHasBatchIDProperty:
    """The previously-undeclared property now has a schema entry."""

    def test_typed_as_datatype_and_functional(self, merged_graph):
        types = set(merged_graph.objects(DYN.hasBatchID, RDF.type))
        assert OWL.DatatypeProperty in types
        assert OWL.FunctionalProperty in types

    def test_domain_is_specimen_batch_id(self, merged_graph):
        domains = set(merged_graph.objects(DYN.hasBatchID, RDFS.domain))
        assert DYN.SpecimenBatchID in domains

    def test_range_is_xsd_string(self, merged_graph):
        ranges = set(merged_graph.objects(DYN.hasBatchID, RDFS.range))
        assert XSD.string in ranges

    def test_form_group_is_identification(self, merged_graph):
        group = merged_graph.value(DYN.hasBatchID, GUI.hasFormGroup)
        assert str(group) == "Identification"

    def test_display_order_is_first(self, merged_graph):
        order = merged_graph.value(DYN.hasBatchID, GUI.hasDisplayOrder)
        assert int(order) == 1


# ============================================================================
# QV provenance annotations (new 2026-05-23)
# ============================================================================

class TestBatchQVProvenanceAnnotations:
    """5 manufacturing QV properties carry gui:requiresProvenance true."""

    @pytest.mark.parametrize("local_name", BATCH_QV_PROPERTIES)
    def test_property_requires_provenance(self, merged_graph, local_name):
        v = merged_graph.value(DYN[local_name], GUI.requiresProvenance)
        assert v is not None, (
            f"dyn:{local_name} is missing gui:requiresProvenance — "
            f"will render as plain QuantityValueWidget instead of "
            f"ProvenancedQuantityValueWidget on batch forms"
        )
        assert bool(v) is True

    @pytest.mark.parametrize("local_name", BATCH_QV_PROPERTIES)
    def test_property_anchors_on_batch(self, merged_graph, local_name):
        # Multi-domain (Specimen + SpecimenBatchID) — assert the batch
        # anchor specifically since that's what makes the property
        # discoverable for the catalog editor.
        domains = set(merged_graph.objects(DYN[local_name], RDFS.domain))
        assert DYN.SpecimenBatchID in domains


# ============================================================================
# Catalog-editor visibility rules (gui_specimen_batch_rules.ttl)
# ============================================================================

class TestBatchFormVisibilityRules:
    """The constraint file ships 6 rules scoped to SpecimenBatchID.

    Two deferred-field hide rules (self-triggered: hasModel,
    hasObservedPorosity) plus four method-↔-parameter visibility
    rules mirroring specimen c013/c014/c015/c016.
    """

    @pytest.fixture(scope="class")
    def constraint_manager(self):
        from dynamat.gui.dependencies.constraint_manager import ConstraintManager
        return ConstraintManager()

    def test_six_batch_constraints_loaded(self, constraint_manager):
        cs = constraint_manager.get_constraints_for_class(str(DYN.SpecimenBatchID))
        assert len(cs) == 6

    @pytest.mark.parametrize("constraint_name,expected_trigger,expected_show", [
        ("specimen_batch_c001", "hasModel",
         {"hasModel"}),
        ("specimen_batch_c002", "hasObservedPorosity",
         {"hasObservedPorosity"}),
        ("specimen_batch_c003", "hasManufacturingMethod",
         {"hasBuildOrientation", "hasLayerThickness"}),
        ("specimen_batch_c004", "hasBuildOrientation",
         {"hasBuildAngle"}),
        ("specimen_batch_c005", "hasManufacturingMethod",
         {"hasMachiningTolerance"}),
        ("specimen_batch_c006", "hasManufacturingMethod",
         {"hasMoltenMetalTemperature",
          "hasMoldTemperature",
          "hasCastCoolingDuration"}),
    ])
    def test_constraint_shape(
        self, constraint_manager, constraint_name, expected_trigger, expected_show
    ):
        cs = constraint_manager.get_constraints_for_class(str(DYN.SpecimenBatchID))
        target = next(
            c for c in cs if c.uri.endswith(constraint_name)
        )
        assert len(target.triggers) == 1
        assert target.triggers[0].endswith(expected_trigger)
        actual_show = {f.split("#")[-1] for f in target.show_fields}
        assert actual_show == expected_show
