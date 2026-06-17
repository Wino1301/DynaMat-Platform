"""Unit tests for dynamat.mechanical.shpb.io.series_config module.

The module exposes two thin wrapper loaders around
:meth:`DomainQueries.get_series_metadata_for_shpb` /
:meth:`DomainQueries.get_windowed_series_metadata` with a process-wide
per-manager cache. The contract this test pins:

- The first call against a fresh ``(id(om), reload_count)`` key hits
  the underlying domain query exactly once.
- Repeated calls with the same key return the cached dict by identity
  (no rebuild).
- Bumping ``reload_count`` invalidates the cache lazily — the next
  call hits the query again.
- Distinct manager instances coexist (one entry per object id).
- Both loaders are independent — windowed cache does not collide with
  the unwindowed cache (different module-level dicts).

Validates that:
- First call populates the cache from ``domain_queries``.
- Repeat calls return identical objects (no rebuild).
- ``reload_count`` change forces a refresh.
- Two managers do not share entries.
- Windowed + unwindowed caches are independent.
"""

import pytest

from dynamat.mechanical.shpb.io import series_config


# ============================================================================
# Helpers — synthetic ontology manager double
# ============================================================================
# We don't want to construct a real OntologyManager just to exercise the
# cache plumbing — the cache key is ``(id(om), om.reload_count)`` and the
# only call into om is ``om.domain_queries.get_series_metadata_for_shpb()``
# / ``om.domain_queries.get_windowed_series_metadata()``. A small stand-in
# is enough.

_DEFAULT_SERIES_TYPE_PAYLOAD = {
    # Templated (wave-decomposed) base series — the simulation loader must
    # strip the "({analysis_method})" placeholder to a wave-free legend.
    "true_stress": {
        "series_type": "https://dynamat.utep.edu/ontology#TrueStress",
        "quantity_kind": "http://qudt.org/vocab/quantitykind/ForcePerArea",
        "unit": "http://qudt.org/vocab/unit/MegaPA",
        "legend_template": "True Stress ({analysis_method})",
        "class_uri": "https://dynamat.utep.edu/ontology#DataSeries",
    },
    # Non-templated — legend passes through unchanged.
    "time": {
        "series_type": "https://dynamat.utep.edu/ontology#Time",
        "quantity_kind": "http://qudt.org/vocab/quantitykind/Time",
        "unit": "http://qudt.org/vocab/unit/MilliSEC",
        "legend_template": "Time",
        "class_uri": "https://dynamat.utep.edu/ontology#DataSeries",
    },
}


class _FakeDomainQueries:
    def __init__(self, series_payload, windowed_payload, series_type_payload):
        self._series_payload = series_payload
        self._windowed_payload = windowed_payload
        self._series_type_payload = series_type_payload
        self.series_calls = 0
        self.windowed_calls = 0
        self.series_type_calls = 0

    def get_series_metadata_for_shpb(self):
        self.series_calls += 1
        return dict(self._series_payload)  # fresh dict each call

    def get_windowed_series_metadata(self):
        self.windowed_calls += 1
        return dict(self._windowed_payload)

    def get_series_type_metadata(self):
        self.series_type_calls += 1
        return dict(self._series_type_payload)


class _FakeManager:
    def __init__(
        self, series_payload=None, windowed_payload=None, series_type_payload=None
    ):
        self.reload_count = 0
        self.domain_queries = _FakeDomainQueries(
            series_payload or {"incident": {"unit": "unit:V"}},
            windowed_payload or {
                "incident_windowed": {"raw_source": "incident"}
            },
            series_type_payload or dict(_DEFAULT_SERIES_TYPE_PAYLOAD),
        )


@pytest.fixture(autouse=True)
def _clear_caches():
    """Module-level caches survive across tests — flush before each."""
    series_config._series_metadata_cache.clear()
    series_config._windowed_metadata_cache.clear()
    series_config._simulation_metadata_cache.clear()
    yield
    series_config._series_metadata_cache.clear()
    series_config._windowed_metadata_cache.clear()
    series_config._simulation_metadata_cache.clear()


@pytest.fixture
def fake_manager():
    return _FakeManager()


# ============================================================================
# get_series_metadata
# ============================================================================

class TestGetSeriesMetadata:
    """Caching contract for :func:`get_series_metadata`."""

    def test_first_call_invokes_domain_query(self, fake_manager):
        result = series_config.get_series_metadata(fake_manager)
        assert fake_manager.domain_queries.series_calls == 1
        assert "incident" in result

    def test_repeat_call_returns_cached_identity(self, fake_manager):
        first = series_config.get_series_metadata(fake_manager)
        second = series_config.get_series_metadata(fake_manager)
        assert second is first
        assert fake_manager.domain_queries.series_calls == 1

    def test_reload_count_bump_invalidates_cache(self, fake_manager):
        first = series_config.get_series_metadata(fake_manager)
        fake_manager.reload_count += 1
        second = series_config.get_series_metadata(fake_manager)
        assert second is not first
        assert fake_manager.domain_queries.series_calls == 2

    def test_distinct_managers_do_not_share_entries(self):
        m1 = _FakeManager(series_payload={"a": {"x": 1}})
        m2 = _FakeManager(series_payload={"b": {"y": 2}})
        r1 = series_config.get_series_metadata(m1)
        r2 = series_config.get_series_metadata(m2)
        assert "a" in r1 and "a" not in r2
        assert "b" in r2 and "b" not in r1
        assert m1.domain_queries.series_calls == 1
        assert m2.domain_queries.series_calls == 1

    def test_cache_is_keyed_on_reload_count_not_value_equality(
        self, fake_manager
    ):
        # Same reload_count → same key even after attribute round-trip
        first = series_config.get_series_metadata(fake_manager)
        fake_manager.reload_count = 0  # explicit reassign to same value
        second = series_config.get_series_metadata(fake_manager)
        assert second is first
        assert fake_manager.domain_queries.series_calls == 1

    def test_returned_dict_contains_payload(self, fake_manager):
        result = series_config.get_series_metadata(fake_manager)
        assert result["incident"] == {"unit": "unit:V"}


# ============================================================================
# get_windowed_series_metadata
# ============================================================================

class TestGetWindowedSeriesMetadata:
    """Caching contract for :func:`get_windowed_series_metadata`."""

    def test_first_call_invokes_domain_query(self, fake_manager):
        result = series_config.get_windowed_series_metadata(fake_manager)
        assert fake_manager.domain_queries.windowed_calls == 1
        assert "incident_windowed" in result

    def test_repeat_call_returns_cached_identity(self, fake_manager):
        first = series_config.get_windowed_series_metadata(fake_manager)
        second = series_config.get_windowed_series_metadata(fake_manager)
        assert second is first
        assert fake_manager.domain_queries.windowed_calls == 1

    def test_reload_count_bump_invalidates_cache(self, fake_manager):
        first = series_config.get_windowed_series_metadata(fake_manager)
        fake_manager.reload_count += 2
        second = series_config.get_windowed_series_metadata(fake_manager)
        assert second is not first
        assert fake_manager.domain_queries.windowed_calls == 2

    def test_distinct_managers_do_not_share_entries(self):
        m1 = _FakeManager(windowed_payload={"a_w": {"raw_source": "a"}})
        m2 = _FakeManager(windowed_payload={"b_w": {"raw_source": "b"}})
        r1 = series_config.get_windowed_series_metadata(m1)
        r2 = series_config.get_windowed_series_metadata(m2)
        assert "a_w" in r1 and "a_w" not in r2
        assert "b_w" in r2 and "b_w" not in r1

    def test_returned_dict_contains_payload(self, fake_manager):
        result = series_config.get_windowed_series_metadata(fake_manager)
        assert result["incident_windowed"] == {"raw_source": "incident"}


# ============================================================================
# get_simulation_series_metadata
# ============================================================================

class TestGetSimulationSeriesMetadata:
    """Base-name series metadata for simulation stress-strain CSVs."""

    def test_strips_wave_placeholder_from_legend(self, fake_manager):
        result = series_config.get_simulation_series_metadata(fake_manager)
        assert result["true_stress"]["legend_name"] == "True Stress"
        assert result["true_stress"]["analysis_method"] is None

    def test_keeps_base_column_name_and_series_type(self, fake_manager):
        result = series_config.get_simulation_series_metadata(fake_manager)
        # Keyed by the bare base name the sim CSV uses (not true_stress_1w).
        assert "true_stress_1w" not in result
        assert result["true_stress"]["series_type"].endswith("#TrueStress")
        assert result["true_stress"]["unit"].endswith("/MegaPA")

    def test_non_templated_legend_passes_through(self, fake_manager):
        result = series_config.get_simulation_series_metadata(fake_manager)
        assert result["time"]["legend_name"] == "Time"

    def test_caches_by_identity(self, fake_manager):
        first = series_config.get_simulation_series_metadata(fake_manager)
        second = series_config.get_simulation_series_metadata(fake_manager)
        assert second is first
        assert fake_manager.domain_queries.series_type_calls == 1

    def test_reload_count_bump_invalidates_cache(self, fake_manager):
        first = series_config.get_simulation_series_metadata(fake_manager)
        fake_manager.reload_count += 1
        second = series_config.get_simulation_series_metadata(fake_manager)
        assert second is not first
        assert fake_manager.domain_queries.series_type_calls == 2


# ============================================================================
# Cache independence
# ============================================================================

class TestCacheIndependence:
    """The two loaders use distinct module-level caches."""

    def test_series_call_does_not_populate_windowed_cache(self, fake_manager):
        series_config.get_series_metadata(fake_manager)
        # Windowed cache stays empty
        assert series_config._windowed_metadata_cache == {}
        # Series cache has one entry
        assert len(series_config._series_metadata_cache) == 1

    def test_windowed_call_does_not_populate_series_cache(self, fake_manager):
        series_config.get_windowed_series_metadata(fake_manager)
        assert series_config._series_metadata_cache == {}
        assert len(series_config._windowed_metadata_cache) == 1

    def test_both_caches_keyed_on_same_tuple_but_separate_dicts(
        self, fake_manager
    ):
        series_config.get_series_metadata(fake_manager)
        series_config.get_windowed_series_metadata(fake_manager)
        # Same (id, reload_count) key in both
        key = (id(fake_manager), fake_manager.reload_count)
        assert key in series_config._series_metadata_cache
        assert key in series_config._windowed_metadata_cache
        # But values are independent objects
        assert (
            series_config._series_metadata_cache[key]
            is not series_config._windowed_metadata_cache[key]
        )


# ============================================================================
# Integration: real OntologyManager (session fixture)
# ============================================================================

class TestRealOntologyManagerIntegration:
    """Smoke: real OntologyManager round-trip via the public API.

    Anchors the contract that the wrappers work against the production
    manager, not just the synthetic double — guards against signature
    drift between :func:`get_series_metadata` and
    :meth:`DomainQueries.get_series_metadata_for_shpb`."""

    def test_get_series_metadata_returns_dict(self, ontology_manager):
        result = series_config.get_series_metadata(ontology_manager)
        assert isinstance(result, dict)

    def test_get_windowed_series_metadata_returns_dict(self, ontology_manager):
        result = series_config.get_windowed_series_metadata(ontology_manager)
        assert isinstance(result, dict)

    def test_real_manager_caches(self, ontology_manager):
        first = series_config.get_series_metadata(ontology_manager)
        second = series_config.get_series_metadata(ontology_manager)
        assert second is first
