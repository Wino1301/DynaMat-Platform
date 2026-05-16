"""Cross-cutting tests for OntologyManager reload, caching, and statistics.

Exercises the lifecycle contract that ties loader, cache, and
statistics together: a reload must invalidate caches and reset
counters; cache stats must accurately reflect hit/miss ratios. This is
a cross-cutting test — it touches multiple components in concert.

Validates that:
- ``reload_ontology`` clears the metadata cache and reloads the graph
  intact.
- The cache hit ratio is computed correctly across a sequence of
  miss-then-hit calls.
- ``get_statistics`` returns every top-level section populated with
  non-None content, including a positive ``total_triples`` count.

Slated for relocation to ``tests/integration/`` once
``/write-integration-tests`` lands.
"""

import pytest


# ============================================================================
# Reload behaviour — cache invalidation + graph reload
# ============================================================================

class TestReload:

    def test_reload_clears_metadata_cache(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)

        # Warm up: trigger a metadata build → entry lands in cache
        ontology_manager.get_class_metadata_for_form(class_uri)
        assert ontology_manager.cache.get_cached_class_metadata(class_uri) is not None

        ontology_manager.reload_ontology()

        # Cache must be empty after reload
        assert ontology_manager.cache.get_cached_class_metadata(class_uri) is None

    def test_reload_preserves_graph_usability(self, ontology_manager):
        ontology_manager.reload_ontology()
        assert len(ontology_manager.graph) > 0
        # Namespace registry still works
        assert ontology_manager.DYN.Specimen is not None


# ============================================================================
# Cache hit ratio
# ============================================================================

class TestCacheHitRatio:

    def test_one_hit_one_miss_yields_fifty_percent(self, ontology_manager):
        """Pin the formula: hits / (hits + misses) * 100."""
        ontology_manager.clear_caches()
        class_uri = str(ontology_manager.DYN.Material)

        ontology_manager.get_class_metadata_for_form(class_uri)  # miss
        ontology_manager.get_class_metadata_for_form(class_uri)  # hit

        stats = ontology_manager.get_statistics()
        cache_ops = stats["execution"]["cache_operations"]
        assert cache_ops["cache_hit_ratio"] == 50.0


# ============================================================================
# Aggregated statistics — payload completeness
# ============================================================================

class TestStatisticsCompleteness:

    def test_every_top_level_section_present(self, ontology_manager):
        stats = ontology_manager.get_statistics()
        for key in ("configuration", "execution", "health", "content",
                    "components"):
            assert key in stats
            assert stats[key] is not None

    def test_content_section_has_total_triples(self, ontology_manager):
        stats = ontology_manager.get_statistics()
        ontology_data = stats["content"]["ontology_data"]
        assert "total_triples" in ontology_data
        assert ontology_data["total_triples"] > 0
