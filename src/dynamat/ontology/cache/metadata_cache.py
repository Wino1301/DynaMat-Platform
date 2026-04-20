"""
In-memory metadata cache for ontology classes, properties, and QUDT terms.

Role
----
Extracted from :mod:`dynamat.ontology.manager` for separation of concerns
and performance.  Holds hot metadata (class metadata, property metadata,
QUDT quantity kinds and units) keyed by URI so repeated GUI-building and
form-generation calls do not re-traverse the RDF graph.  Values are
stored opaquely — the cache does not know or depend on the ontology
schema; callers own the concrete metadata types.

Ontology Terms
--------------
None — this module is ontology-agnostic.  Keys are URI strings but no
RDF class or property is referenced by name.  See
:mod:`dynamat.ontology.manager` for the semantic layer that feeds this
cache.

Related Modules
---------------
- :mod:`dynamat.ontology.manager` — primary consumer; populates and
  reads the cache while building form metadata.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import time

logger = logging.getLogger(__name__)


@dataclass
class CacheStats:
    """
    Snapshot of cache occupancy and hit/miss counters.

    Returned by :meth:`MetadataCache.get_cache_stats` for diagnostic
    dashboards, logs, and tests.

    Attributes
    ----------
    classes_cached : int
        Number of class-metadata entries currently cached.
    properties_cached : int
        Number of property-metadata entries currently cached.
    qudt_units_cached : int
        Number of QUDT unit entries currently cached.
    last_updated : float or None
        Unix timestamp of the most recent mutating operation,
        or ``None`` if the cache has never been written.
    cache_hits : int
        Cumulative hit count across all cache categories.
    cache_misses : int
        Cumulative miss count across all cache categories.
    """
    classes_cached: int
    properties_cached: int
    qudt_units_cached: int
    last_updated: Optional[float]
    cache_hits: int
    cache_misses: int


class MetadataCache:
    """
    In-memory cache for frequently accessed ontology metadata.

    Holds four independent dictionaries: class metadata, property
    metadata, QUDT quantity kinds, and QUDT units.  Every read bumps a
    hit or miss counter; every write stamps ``last_updated``.  Values
    are opaque (``Any``) — the cache is a generic URI → object map and
    does not validate payload types.

    Attributes
    ----------
    classes_cache : dict[str, Any]
        URI → ``ClassMetadata``.
    properties_cache : dict[str, Any]
        URI → ``PropertyMetadata``.
    quantity_kinds_cache : dict[str, dict]
        URI → QUDT quantity-kind dict.
    units_cache : dict[str, dict]
        URI → QUDT unit dict.

    See Also
    --------
    dynamat.ontology.manager.OntologyManager :
        Primary consumer; populates the cache during form metadata
        construction.
    """

    def __init__(self):
        # Core metadata caches
        self.classes_cache = {}
        self.properties_cache = {}

        # QUDT caches
        self.quantity_kinds_cache = {}
        self.units_cache = {}

        # Cache statistics
        self._cache_hits = 0
        self._cache_misses = 0
        self._last_updated = None

        logger.info("Metadata cache initialized")

    def cache_class_metadata(self, class_uri: str, metadata: Any):
        """
        Store class metadata under its URI.

        Parameters
        ----------
        class_uri : str
            Full URI of the RDF class.
        metadata : Any
            A ``ClassMetadata`` object (opaque to this module).
        """
        self.classes_cache[class_uri] = metadata
        self._last_updated = time.time()
        logger.debug(f"Cached metadata for class: {class_uri}")

    def get_cached_class_metadata(self, class_uri: str) -> Optional[Any]:
        """
        Retrieve cached class metadata, updating hit/miss counters.

        Parameters
        ----------
        class_uri : str
            Full URI of the RDF class.

        Returns
        -------
        Any or None
            The cached ``ClassMetadata`` object, or ``None`` on miss.
        """
        if class_uri in self.classes_cache:
            self._cache_hits += 1
            logger.debug(f"Cache hit for class: {class_uri}")
            return self.classes_cache[class_uri]
        else:
            self._cache_misses += 1
            logger.debug(f"Cache miss for class: {class_uri}")
            return None

    def cache_property_metadata(self, property_uri: str, metadata: Any):
        """
        Store property metadata under its URI.

        Parameters
        ----------
        property_uri : str
            Full URI of the RDF property.
        metadata : Any
            A ``PropertyMetadata`` object (opaque to this module).
        """
        self.properties_cache[property_uri] = metadata
        self._last_updated = time.time()
        logger.debug(f"Cached metadata for property: {property_uri}")

    def get_cached_property_metadata(self, property_uri: str) -> Optional[Any]:
        """
        Retrieve cached property metadata, updating hit/miss counters.

        Parameters
        ----------
        property_uri : str
            Full URI of the RDF property.

        Returns
        -------
        Any or None
            The cached ``PropertyMetadata`` object, or ``None`` on miss.
        """
        if property_uri in self.properties_cache:
            self._cache_hits += 1
            return self.properties_cache[property_uri]
        else:
            self._cache_misses += 1
            return None

    def cache_quantity_kind(self, qk_uri: str, qk_data: Dict[str, Any]):
        """
        Store a QUDT quantity-kind entry.

        Parameters
        ----------
        qk_uri : str
            Full URI of the ``qkdv:`` quantity kind.
        qk_data : dict
            Quantity-kind metadata payload.
        """
        self.quantity_kinds_cache[qk_uri] = qk_data
        self._last_updated = time.time()

    def get_cached_quantity_kind(self, qk_uri: str) -> Optional[Dict[str, Any]]:
        """Retrieve a cached QUDT quantity-kind entry, or None on miss."""
        if qk_uri in self.quantity_kinds_cache:
            self._cache_hits += 1
            return self.quantity_kinds_cache[qk_uri]
        else:
            self._cache_misses += 1
            return None

    def cache_unit(self, unit_uri: str, unit_data: Dict[str, Any]):
        """
        Store a QUDT unit entry.

        Parameters
        ----------
        unit_uri : str
            Full URI of the ``unit:`` term.
        unit_data : dict
            Unit metadata payload.
        """
        self.units_cache[unit_uri] = unit_data
        self._last_updated = time.time()

    def get_cached_unit(self, unit_uri: str) -> Optional[Dict[str, Any]]:
        """Retrieve a cached QUDT unit entry, or None on miss."""
        if unit_uri in self.units_cache:
            self._cache_hits += 1
            return self.units_cache[unit_uri]
        else:
            self._cache_misses += 1
            return None

    def clear_all_caches(self):
        """Clear every cache and reset hit/miss counters."""
        self.classes_cache.clear()
        self.properties_cache.clear()
        self.quantity_kinds_cache.clear()
        self.units_cache.clear()

        self._cache_hits = 0
        self._cache_misses = 0
        self._last_updated = time.time()

        logger.info("All caches cleared")

    def clear_class_cache(self):
        """Clear only the class-metadata cache."""
        self.classes_cache.clear()
        logger.info("Class metadata cache cleared")

    def clear_property_cache(self):
        """Clear only the property-metadata cache."""
        self.properties_cache.clear()
        logger.info("Property metadata cache cleared")

    def clear_qudt_cache(self):
        """Clear both QUDT caches (quantity kinds + units)."""
        self.quantity_kinds_cache.clear()
        self.units_cache.clear()
        logger.info("QUDT caches cleared")

    def get_cache_stats(self) -> CacheStats:
        """
        Return a snapshot of occupancy and hit/miss counters.

        Returns
        -------
        CacheStats
            Frozen snapshot of cache occupancy and counters.
        """
        return CacheStats(
            classes_cached=len(self.classes_cache),
            properties_cached=len(self.properties_cache),
            qudt_units_cached=len(self.units_cache),
            last_updated=self._last_updated,
            cache_hits=self._cache_hits,
            cache_misses=self._cache_misses
        )

    def get_cached_class_uris(self) -> List[str]:
        """Return all currently cached class URIs."""
        return list(self.classes_cache.keys())

    def get_cached_property_uris(self) -> List[str]:
        """Return all currently cached property URIs."""
        return list(self.properties_cache.keys())

    def is_class_cached(self, class_uri: str) -> bool:
        """Return ``True`` if *class_uri* has a cached entry."""
        return class_uri in self.classes_cache

    def is_property_cached(self, property_uri: str) -> bool:
        """Return ``True`` if *property_uri* has a cached entry."""
        return property_uri in self.properties_cache

    def get_cache_hit_ratio(self) -> float:
        """Return the hit ratio across all categories as a percentage."""
        total_requests = self._cache_hits + self._cache_misses
        if total_requests == 0:
            return 0.0
        return (self._cache_hits / total_requests) * 100.0
