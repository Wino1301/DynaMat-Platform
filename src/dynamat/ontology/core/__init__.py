"""
Ontology core package — TTL loader and namespace registry.

Re-exports :class:`OntologyLoader` and :class:`NamespaceManager` so
consumers can write ``from dynamat.ontology.core import OntologyLoader``
instead of reaching into submodule paths.  Also re-exports
:class:`LoaderStatistics` — the TypedDict returned by
:meth:`OntologyLoader.get_statistics` — since it is part of the public
API surface.
"""

from .namespace_manager import NamespaceManager
from .ontology_loader import LoaderStatistics, OntologyLoader

__all__ = ["LoaderStatistics", "NamespaceManager", "OntologyLoader"]
