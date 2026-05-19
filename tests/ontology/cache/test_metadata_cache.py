"""Tests for dynamat.ontology.cache.metadata_cache.

In-memory URI → metadata cache.  Ontology-agnostic: payloads are
opaque (``Any``) and the cache neither validates nor inspects them.
Four independent compartments (classes, properties, quantity kinds,
units) each with their own cache-and-get pair, plus shared hit/miss
counters and ``last_updated`` timestamp.

Validates that:
- ``CacheStats`` dataclass exposes the six documented fields.
- Fresh cache: all compartments empty, hit/miss counters at zero,
  ``last_updated is None`` (never written).
- Round-trip per compartment: ``cache_X`` then ``get_cached_X``
  returns the same payload object (no defensive copy).
- Cache-miss path: ``get_cached_X`` returns ``None`` and increments
  the miss counter.
- Cache-hit path: ``get_cached_X`` returns the value and increments
  the hit counter.
- ``last_updated`` is set on every mutating call (cache_X /
  clear_all / clear_qudt).
- Selective clears: ``clear_class_cache`` empties only classes;
  ``clear_property_cache`` empties only properties;
  ``clear_qudt_cache`` empties both QUDT compartments.
- ``clear_all_caches`` empties everything AND resets hit/miss
  counters.
- ``is_class_cached`` / ``is_property_cached`` reflect membership.
- ``get_cached_class_uris`` / ``get_cached_property_uris`` return a
  list of currently cached URIs.
- ``get_cache_hit_ratio`` returns ``0.0`` when no requests have been
  made, otherwise the ratio as a percentage.
- ``get_cache_stats`` returns a ``CacheStats`` snapshot with the
  current occupancy + counters.
"""

from __future__ import annotations

import time

import pytest

from dynamat.ontology.cache.metadata_cache import CacheStats, MetadataCache


@pytest.fixture
def cache():
    return MetadataCache()


# ============================================================================
# CacheStats dataclass
# ============================================================================

class TestCacheStats:

    def test_fields(self):
        stats = CacheStats(
            classes_cached=1,
            properties_cached=2,
            qudt_units_cached=3,
            last_updated=None,
            cache_hits=4,
            cache_misses=5,
        )
        assert stats.classes_cached == 1
        assert stats.properties_cached == 2
        assert stats.qudt_units_cached == 3
        assert stats.last_updated is None
        assert stats.cache_hits == 4
        assert stats.cache_misses == 5


# ============================================================================
# Fresh-cache state
# ============================================================================

class TestFreshCache:

    def test_classes_compartment_empty(self, cache):
        assert cache.classes_cache == {}

    def test_properties_compartment_empty(self, cache):
        assert cache.properties_cache == {}

    def test_quantity_kinds_compartment_empty(self, cache):
        assert cache.quantity_kinds_cache == {}

    def test_units_compartment_empty(self, cache):
        assert cache.units_cache == {}

    def test_hit_miss_counters_zero(self, cache):
        stats = cache.get_cache_stats()
        assert stats.cache_hits == 0
        assert stats.cache_misses == 0

    def test_last_updated_is_none(self, cache):
        stats = cache.get_cache_stats()
        assert stats.last_updated is None


# ============================================================================
# Round-trip per compartment
# ============================================================================

class TestRoundTrip:

    def test_class_metadata_round_trips(self, cache):
        payload = object()
        cache.cache_class_metadata("dyn:Specimen", payload)
        assert cache.get_cached_class_metadata("dyn:Specimen") is payload

    def test_property_metadata_round_trips(self, cache):
        payload = object()
        cache.cache_property_metadata("dyn:hasLength", payload)
        assert cache.get_cached_property_metadata("dyn:hasLength") is payload

    def test_quantity_kind_round_trips(self, cache):
        payload = {"label": "Length"}
        cache.cache_quantity_kind("qkdv:Length", payload)
        assert cache.get_cached_quantity_kind("qkdv:Length") is payload

    def test_unit_round_trips(self, cache):
        payload = {"symbol": "mm"}
        cache.cache_unit("unit:MilliM", payload)
        assert cache.get_cached_unit("unit:MilliM") is payload


# ============================================================================
# Hit / miss counters
# ============================================================================

class TestHitMissCounters:

    def test_miss_returns_none_and_increments_misses(self, cache):
        result = cache.get_cached_class_metadata("dyn:Nonexistent")
        assert result is None
        assert cache.get_cache_stats().cache_misses == 1

    def test_hit_returns_value_and_increments_hits(self, cache):
        payload = object()
        cache.cache_class_metadata("dyn:Specimen", payload)
        cache.get_cached_class_metadata("dyn:Specimen")
        assert cache.get_cache_stats().cache_hits == 1
        assert cache.get_cache_stats().cache_misses == 0

    def test_property_miss_increments_misses(self, cache):
        cache.get_cached_property_metadata("dyn:Nonexistent")
        assert cache.get_cache_stats().cache_misses == 1

    def test_quantity_kind_hit_increments_hits(self, cache):
        cache.cache_quantity_kind("qkdv:Length", {})
        cache.get_cached_quantity_kind("qkdv:Length")
        assert cache.get_cache_stats().cache_hits == 1

    def test_unit_hit_increments_hits(self, cache):
        cache.cache_unit("unit:MilliM", {})
        cache.get_cached_unit("unit:MilliM")
        assert cache.get_cache_stats().cache_hits == 1


# ============================================================================
# last_updated stamps
# ============================================================================

class TestLastUpdatedTimestamps:

    def test_set_after_class_cache(self, cache):
        before = time.time()
        cache.cache_class_metadata("dyn:Specimen", object())
        after = time.time()
        ts = cache.get_cache_stats().last_updated
        assert ts is not None
        assert before <= ts <= after

    def test_set_after_property_cache(self, cache):
        cache.cache_property_metadata("dyn:hasLength", object())
        assert cache.get_cache_stats().last_updated is not None

    def test_set_after_quantity_kind_cache(self, cache):
        cache.cache_quantity_kind("qkdv:Length", {})
        assert cache.get_cache_stats().last_updated is not None

    def test_set_after_unit_cache(self, cache):
        cache.cache_unit("unit:MilliM", {})
        assert cache.get_cache_stats().last_updated is not None

    def test_set_after_clear_all(self, cache):
        cache.clear_all_caches()
        # clear_all_caches stamps last_updated.
        assert cache.get_cache_stats().last_updated is not None


# ============================================================================
# Selective clears
# ============================================================================

class TestSelectiveClears:

    def test_clear_class_cache_only(self, cache):
        cache.cache_class_metadata("dyn:Specimen", object())
        cache.cache_property_metadata("dyn:hasLength", object())
        cache.clear_class_cache()
        assert cache.classes_cache == {}
        # Properties left intact.
        assert "dyn:hasLength" in cache.properties_cache

    def test_clear_property_cache_only(self, cache):
        cache.cache_class_metadata("dyn:Specimen", object())
        cache.cache_property_metadata("dyn:hasLength", object())
        cache.clear_property_cache()
        assert cache.properties_cache == {}
        assert "dyn:Specimen" in cache.classes_cache

    def test_clear_qudt_cache_clears_both_compartments(self, cache):
        cache.cache_quantity_kind("qkdv:Length", {})
        cache.cache_unit("unit:MilliM", {})
        cache.clear_qudt_cache()
        assert cache.quantity_kinds_cache == {}
        assert cache.units_cache == {}


# ============================================================================
# clear_all_caches
# ============================================================================

class TestClearAllCaches:

    def test_empties_every_compartment(self, cache):
        cache.cache_class_metadata("dyn:Specimen", object())
        cache.cache_property_metadata("dyn:hasLength", object())
        cache.cache_quantity_kind("qkdv:Length", {})
        cache.cache_unit("unit:MilliM", {})
        cache.clear_all_caches()
        assert cache.classes_cache == {}
        assert cache.properties_cache == {}
        assert cache.quantity_kinds_cache == {}
        assert cache.units_cache == {}

    def test_resets_hit_miss_counters(self, cache):
        cache.cache_class_metadata("dyn:Specimen", object())
        cache.get_cached_class_metadata("dyn:Specimen")  # hit
        cache.get_cached_class_metadata("dyn:Missing")   # miss
        cache.clear_all_caches()
        stats = cache.get_cache_stats()
        assert stats.cache_hits == 0
        assert stats.cache_misses == 0


# ============================================================================
# Membership + URI lists
# ============================================================================

class TestMembershipAndUris:

    def test_is_class_cached(self, cache):
        assert not cache.is_class_cached("dyn:Specimen")
        cache.cache_class_metadata("dyn:Specimen", object())
        assert cache.is_class_cached("dyn:Specimen")

    def test_is_property_cached(self, cache):
        assert not cache.is_property_cached("dyn:hasLength")
        cache.cache_property_metadata("dyn:hasLength", object())
        assert cache.is_property_cached("dyn:hasLength")

    def test_get_cached_class_uris(self, cache):
        cache.cache_class_metadata("dyn:Specimen", object())
        cache.cache_class_metadata("dyn:Material", object())
        uris = cache.get_cached_class_uris()
        assert set(uris) == {"dyn:Specimen", "dyn:Material"}

    def test_get_cached_property_uris(self, cache):
        cache.cache_property_metadata("dyn:hasLength", object())
        uris = cache.get_cached_property_uris()
        assert uris == ["dyn:hasLength"]

    def test_get_cached_class_uris_returns_list(self, cache):
        # Defensive contract: returns a list, not a dict_keys view.
        cache.cache_class_metadata("dyn:Specimen", object())
        assert isinstance(cache.get_cached_class_uris(), list)


# ============================================================================
# get_cache_hit_ratio
# ============================================================================

class TestHitRatio:

    def test_zero_when_no_requests(self, cache):
        assert cache.get_cache_hit_ratio() == 0.0

    def test_one_hundred_percent_all_hits(self, cache):
        cache.cache_class_metadata("dyn:X", object())
        for _ in range(5):
            cache.get_cached_class_metadata("dyn:X")
        assert cache.get_cache_hit_ratio() == 100.0

    def test_fifty_percent_split(self, cache):
        cache.cache_class_metadata("dyn:X", object())
        cache.get_cached_class_metadata("dyn:X")        # hit
        cache.get_cached_class_metadata("dyn:Missing")  # miss
        assert cache.get_cache_hit_ratio() == 50.0


# ============================================================================
# get_cache_stats snapshot
# ============================================================================

class TestGetCacheStats:

    def test_returns_cache_stats_instance(self, cache):
        assert isinstance(cache.get_cache_stats(), CacheStats)

    def test_reflects_current_occupancy(self, cache):
        cache.cache_class_metadata("dyn:A", object())
        cache.cache_class_metadata("dyn:B", object())
        cache.cache_property_metadata("dyn:p", object())
        cache.cache_unit("unit:MilliM", {})
        stats = cache.get_cache_stats()
        assert stats.classes_cached == 2
        assert stats.properties_cached == 1
        assert stats.qudt_units_cached == 1
