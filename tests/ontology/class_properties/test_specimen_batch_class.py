"""Shape tests for src/dynamat/ontology/class_properties/specimen_batch_class.ttl.

SpecimenBatchID was opted into the catalog editor 2026-05-23 — the
class already carried ``rdfs:subClassOf dyn:Entity`` +
``gui:allowsUserCreation true`` from the lattice-generation pass, so
the catalog opt-in side was no-op.  Two changes that matter:

1. The 5 manufacturing-parameter QV properties shared with Specimen
   (``hasLayerThickness``, ``hasMachiningTolerance``,
   ``hasMoltenMetalTemperature``, ``hasMoldTemperature``,
   ``hasCastCoolingDuration``) gained ``gui:requiresProvenance true``
   so the source / citation / contributor / created plumbing applies
   on the batch form.  Side-effect: same annotation renders these
   properties as the cousin widget on Specimen forms too — they're
   multi-domained.
2. The 4 batch fixtures migrated to user_data with cleaned-up URIs.
   URIs come from the catalog editor's Strategy 0 (sanitised
   ``rdfs:label``); the class is in
   :data:`IndividualManagerWidget.NO_CLASS_PREFIX_CLASSES` so the
   URI is the bare label (``dyn:BATCH_SS316_2025_01``).  An earlier
   session iteration introduced a ``dyn:hasBatchID`` datatype
   property to drive the URI, but it was a third source of truth
   that could drift from URI + label — removed.

Validates that:
- ``dyn:SpecimenBatchID`` carries ``rdfs:subClassOf dyn:Entity`` +
  ``gui:allowsUserCreation true`` (catalog editor pre-conditions —
  regression guards, not new annotations).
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
    """The constraint file ships 5 rules scoped to SpecimenBatchID.

    Two deferred-field hide rules (self-triggered: hasModel,
    hasObservedPorosity) plus three method-↔-parameter visibility
    rules mirroring specimen c013/c015/c016.  The c014 mirror
    (``gui:specimen_batch_c004``, build angle) was removed 2026-10-09:
    ``dyn:hasBuildAngle`` has domain ``dyn:Specimen`` only, so the batch
    form never carries its target.
    """

    @pytest.fixture(scope="class")
    def constraint_manager(self):
        from dynamat.gui.dependencies.constraint_manager import ConstraintManager
        return ConstraintManager()

    def test_five_batch_constraints_loaded(self, constraint_manager):
        cs = constraint_manager.get_constraints_for_class(str(DYN.SpecimenBatchID))
        assert len(cs) == 5

    def test_no_batch_rule_targets_a_field_off_the_batch_form(
        self, constraint_manager, ontology_manager,
    ):
        """Every show / hide target of a batch rule is on the batch form."""
        form = {
            p.uri for p in ontology_manager.get_class_metadata_for_form(
                str(DYN.SpecimenBatchID)).properties
        }
        cs = constraint_manager.get_constraints_for_class(str(DYN.SpecimenBatchID))
        off_form = sorted(
            f"{c.uri}: {f}" for c in cs
            for f in (c.show_fields or []) + (c.hide_fields or []) if f not in form
        )
        assert not off_form, off_form

    @pytest.mark.parametrize("constraint_name,expected_trigger,expected_show", [
        ("specimen_batch_c001", "hasModel",
         {"hasModel"}),
        ("specimen_batch_c002", "hasObservedPorosity",
         {"hasObservedPorosity"}),
        ("specimen_batch_c003", "hasManufacturingMethod",
         {"hasBuildOrientation", "hasLayerThickness"}),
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
