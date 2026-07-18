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


# ============================================================================
# Disk-backed InstanceQueryBuilder registry (Layer 2 of the instance cache)
# ============================================================================

class TestInstanceIndexRegistry:
    """OntologyManager.get_instance_index returns a shared
    InstanceQueryBuilder per (directory, class_uri, file_pattern,
    recursive) key, with invalidation driven by disk_reload_count
    bumps from writers."""

    def test_disk_reload_count_starts_at_zero(self):
        """A freshly constructed manager starts its disk epoch at 0.

        Deliberately builds its own instance: the shared session-scoped
        ``ontology_manager`` fixture accumulates ``bump_disk_reload_count``
        calls from writer tests elsewhere in the suite, so asserting 0 on
        it is order-dependent (it passed file-local runs and failed the
        full suite).
        """
        from dynamat.ontology import OntologyManager

        om = OntologyManager()
        assert om.disk_reload_count == 0

    def test_bump_disk_reload_count_increments(self, ontology_manager):
        before = ontology_manager.disk_reload_count
        ontology_manager.bump_disk_reload_count()
        assert ontology_manager.disk_reload_count == before + 1

    def test_get_instance_index_returns_shared_builder(
        self, ontology_manager, tmp_path,
    ):
        """Same key → same builder instance across calls."""
        first = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        second = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        assert first is second

    def test_different_class_uris_get_distinct_builders(
        self, ontology_manager, tmp_path,
    ):
        s = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        m = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#MechanicalTest",
            "*_test.ttl",
        )
        assert s is not m

    def test_different_recursive_flag_keyed_separately(
        self, ontology_manager, tmp_path,
    ):
        flat = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*.ttl", recursive=False,
        )
        deep = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*.ttl", recursive=True,
        )
        assert flat is not deep

    def test_bump_triggers_rescan_on_next_get(
        self, ontology_manager, tmp_path, monkeypatch,
    ):
        """Stale snapshot → builder.scan_and_index runs again before return."""
        builder = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )

        scan_calls: list = []
        original = builder.scan_and_index

        def _spy(directory, class_uri, file_pattern="*.ttl", recursive=False):
            scan_calls.append((directory, class_uri, file_pattern, recursive))
            return original(directory, class_uri, file_pattern, recursive=recursive)

        monkeypatch.setattr(builder, "scan_and_index", _spy)

        # No bump → no rescan
        ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        assert scan_calls == []

        # Bump → rescan on next read
        ontology_manager.bump_disk_reload_count()
        ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        assert len(scan_calls) == 1

    def test_missing_directory_returns_empty_builder(
        self, ontology_manager, tmp_path,
    ):
        """A non-existent directory is tolerated; the builder is registered
        with an empty index."""
        missing = tmp_path / "no_such_dir"
        assert not missing.exists()

        builder = ontology_manager.get_instance_index(
            missing, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        # Builder exists; nothing was indexed (no scan attempted).
        assert builder is not None
        assert "https://dynamat.utep.edu/ontology#Specimen" not in builder.indexed_classes

    def test_reload_ontology_clears_index_registry(
        self, ontology_manager, tmp_path,
    ):
        ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        assert ontology_manager._instance_indices

        ontology_manager.reload_ontology()
        assert ontology_manager._instance_indices == {}
