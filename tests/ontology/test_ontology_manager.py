"""Unit tests for dynamat.ontology.manager (OntologyManager facade).

OntologyManager is the platform-wide entry point: it wires the loader,
namespace registry, cache, SPARQL executor, domain queries, schema
builder, and QUDT manager into one object. Tests validate the
initialization invariants and the small set of top-level convenience
methods exposed on the manager itself; the sub-components have their
own dedicated test files.

Validates that:
- The graph loads on construction with a non-empty triple set.
- Top-level namespace accessors (``DYN``, ``QUDT``) match
  ``NamespaceManager``'s canonical URIs.
- ``get_all_classes`` returns the ontology's class list including
  known core classes (Specimen, Material, MechanicalTest).
- ``get_statistics`` aggregates loader + executor + schema-builder
  payloads into the documented top-level shape.
"""

import pytest


# ============================================================================
# Initialization invariants
# ============================================================================

class TestInitialization:

    def test_graph_is_loaded(self, ontology_manager):
        assert ontology_manager.graph is not None
        assert len(ontology_manager.graph) > 0

    def test_loader_is_marked_loaded(self, ontology_manager):
        assert ontology_manager.loader.is_loaded()

    def test_loader_reports_files_loaded(self, ontology_manager):
        assert ontology_manager.loader.get_files_loaded_count() > 0


# ============================================================================
# Top-level namespace accessors
# ============================================================================

class TestNamespaceAccess:

    def test_dyn_canonical_uri(self, ontology_manager):
        assert str(ontology_manager.DYN) == "https://dynamat.utep.edu/ontology#"

    def test_qudt_present(self, ontology_manager):
        assert ontology_manager.QUDT is not None
        assert str(ontology_manager.QUDT) == "http://qudt.org/schema/qudt/"

    def test_namespace_manager_attached(self, ontology_manager):
        assert ontology_manager.namespace_manager is not None
        # Manager's DYN must be identity-equal to the namespace manager's
        assert ontology_manager.DYN is ontology_manager.namespace_manager.DYN


# ============================================================================
# Top-level class enumeration (thin delegate to domain_queries)
# ============================================================================

class TestGetAllClasses:

    def test_returns_nonempty_list(self, ontology_manager):
        classes = ontology_manager.get_all_classes()
        assert len(classes) > 0

    def test_includes_known_core_classes(self, ontology_manager):
        classes = ontology_manager.get_all_classes()
        assert any("Specimen" in c for c in classes)
        assert any("Material" in c for c in classes)
        assert any("MechanicalTest" in c for c in classes)


# ============================================================================
# Aggregated statistics — top-level shape
# ============================================================================

class TestGetStatistics:
    """Manager's get_statistics composes sub-component stats into a single
    payload consumed by health dashboards + tests. Detailed shape pinning
    of the sub-payloads lives in the per-component test files."""

    def test_top_level_sections_present(self, ontology_manager):
        stats = ontology_manager.get_statistics()
        for key in ("configuration", "execution", "health", "content",
                    "components"):
            assert key in stats
            assert stats[key] is not None

    def test_health_components_report_loader_ready(self, ontology_manager):
        stats = ontology_manager.get_statistics()
        assert stats["health"]["components"]["loader_ready"] is True
        assert stats["health"]["components"]["graph_initialized"] is True

    def test_content_section_carries_total_triples(self, ontology_manager):
        stats = ontology_manager.get_statistics()
        ontology_data = stats["content"]["ontology_data"]
        assert "total_triples" in ontology_data
        assert ontology_data["total_triples"] > 0
