"""Shape tests for src/dynamat/ontology/class_properties/phase_description_class.ttl.

PhaseDescription was opted into the catalog editor 2026-05-23 — class
became a ``dyn:Entity`` subclass (entity-stamp metadata applies) and
gained ``gui:allowsUserCreation true`` so the IndividualManagerWidget
surfaces it in the class combo.  These tests pin those two changes
against silent ontology drift, and confirm all 4 phase properties
keep their ``rdfs:domain`` anchor on ``dyn:PhaseDescription`` so the
GUI schema builder still discovers them.

Validates that:
- ``dyn:PhaseDescription`` is annotated with ``gui:allowsUserCreation
  true`` (catalog-editor opt-in).
- ``dyn:PhaseDescription`` carries ``rdfs:subClassOf dyn:Entity``
  (entity-stamp dispatch precondition).
- All 4 phase properties (``hasPhase1Material``,
  ``hasPhase2Material``, ``hasPhase1VolumeFraction``,
  ``hasPhase2VolumeFraction``) carry ``rdfs:domain dyn:PhaseDescription``
  among their domain triples — the latent-gap regression guard
  established when 10 Material QV properties were back-filled in
  commit ``aae5163``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Namespace

DYN = Namespace("https://dynamat.utep.edu/ontology#")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")
RDFS = Namespace("http://www.w3.org/2000/01/rdf-schema#")

PHASE_PROPERTIES = [
    "hasPhase1Material",
    "hasPhase2Material",
    "hasPhase1VolumeFraction",
    "hasPhase2VolumeFraction",
]


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def merged_graph():
    """Parse the class TTL + the core TTL (where the class is defined)."""
    base = Path(__file__).resolve().parents[3] / "src" / "dynamat" / "ontology"
    g = Graph()
    g.parse(str(base / "core" / "DynaMat_core.ttl"), format="turtle")
    g.parse(str(base / "class_properties" / "phase_description_class.ttl"),
            format="turtle")
    return g


# ============================================================================
# Class-level catalog-editor opt-in
# ============================================================================

class TestPhaseDescriptionClassAnnotations:
    """``gui:allowsUserCreation`` + ``rdfs:subClassOf dyn:Entity``."""

    def test_allows_user_creation_true(self, merged_graph):
        v = merged_graph.value(DYN.PhaseDescription, GUI.allowsUserCreation)
        assert v is not None, (
            "dyn:PhaseDescription is missing gui:allowsUserCreation — "
            "catalog editor will not surface the class"
        )
        assert bool(v) is True

    def test_subclass_of_entity(self, merged_graph):
        parents = set(merged_graph.objects(DYN.PhaseDescription, RDFS.subClassOf))
        assert DYN.Entity in parents, (
            "dyn:PhaseDescription must subclass dyn:Entity for the "
            "entity-stamp metadata (hasCreatedBy/Date/AppVersion) to "
            "apply on catalog saves"
        )


# ============================================================================
# Property domain anchors
# ============================================================================

class TestPhasePropertyDomains:
    """Every phase property anchors on dyn:PhaseDescription."""

    @pytest.mark.parametrize("local_name", PHASE_PROPERTIES)
    def test_property_has_phase_description_in_domain(
        self, merged_graph, local_name
    ):
        domains = set(merged_graph.objects(DYN[local_name], RDFS.domain))
        assert DYN.PhaseDescription in domains, (
            f"dyn:{local_name} is missing rdfs:domain dyn:PhaseDescription — "
            f"the GUI schema builder's domain-filtered SPARQL would drop "
            f"this property from get_class_metadata_for_form('dyn:PhaseDescription')"
        )
