"""
Ontology cache package — URI-keyed in-memory metadata cache.

Re-exports :class:`MetadataCache` and :class:`CacheStats` from
:mod:`dynamat.ontology.cache.metadata_cache` so consumers can write
``from dynamat.ontology.cache import MetadataCache``.
"""

from .metadata_cache import CacheStats, MetadataCache

__all__ = ["CacheStats", "MetadataCache"]
