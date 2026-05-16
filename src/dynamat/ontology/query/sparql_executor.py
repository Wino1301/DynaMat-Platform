"""
Low-level SPARQL query execution and result post-processing.

Role
----
Wraps an :class:`rdflib.Graph` so higher-level query layers (such as
:class:`~dynamat.ontology.query.domain_queries.DomainQueries` and
:class:`~dynamat.ontology.query.instance_query_builder.InstanceQueryBuilder`)
can run SPARQL without re-implementing prefix handling, result
post-processing, or caching.  Every registered namespace from the
injected :class:`NamespaceManager` is folded into each query so callers
can write ``dyn:hasSpecimenID`` instead of the full URI.

This module is the intended boundary for SPARQL-injection-safe usage:
query strings stay structural; user-supplied values go through the
``bindings`` argument and reach :func:`rdflib.plugins.sparql.prepareQuery`
via ``initBindings``.  Migrating f-string SPARQL in
:mod:`dynamat.ontology.query.domain_queries` and callers to use
``bindings`` is tracked as a separate hardening task.

Ontology Terms
--------------
None — this module is RDF-triple-agnostic.  It executes whatever SPARQL
its callers pass in.  Registered prefixes live in
:class:`~dynamat.ontology.core.NamespaceManager`.

Related Modules
---------------
- :mod:`dynamat.ontology.core` — supplies :class:`NamespaceManager`
  whose prefix registry is injected into every query.
- :mod:`dynamat.ontology.query.domain_queries` — primary caller;
  builds SPARQL strings and delegates here.
- :mod:`dynamat.ontology.query.instance_query_builder` — also consumes
  this executor for instance-level reads.
"""

import logging
import time
from typing import Any, Dict, List, Optional

from rdflib import Graph
from rdflib.plugins.sparql import prepareQuery

from ..core import NamespaceManager

logger = logging.getLogger(__name__)


class SPARQLExecutor:
    """
    Execute SPARQL queries against an ontology graph with prefix injection and caching.

    Resolves every registered namespace from the injected
    :class:`NamespaceManager`, prepends them to each query string, and
    runs the query via :func:`rdflib.plugins.sparql.prepareQuery` with
    optional ``initBindings``.  Result rows are flattened to plain
    Python dicts (``rdflib.Literal.toPython()`` is used when available).
    An opt-in in-memory cache keyed by ``(query, bindings)`` exists;
    :class:`~dynamat.ontology.manager.OntologyManager` clears it
    automatically from :meth:`reload_ontology` and :meth:`clear_caches`,
    so ad-hoc callers do not normally need to invalidate by hand.

    Parameters
    ----------
    graph : rdflib.Graph
        The RDF graph to query.
    namespace_manager : NamespaceManager
        Supplies the prefix table prepended to every query.

    Attributes
    ----------
    graph : rdflib.Graph
        The injected graph.
    namespace_manager : NamespaceManager
        The injected namespace registry.
    _query_cache : dict
        Hash(query + bindings) → processed result list.

    Notes
    -----
    Prefer passing user-supplied values through ``bindings`` rather than
    interpolating them into the query string.  :func:`prepareQuery` +
    ``initBindings`` treats them as parameter bindings, which is the
    parameterised-query equivalent and defeats SPARQL injection.
    """

    def __init__(self, graph: Graph, namespace_manager: NamespaceManager):
        self.graph = graph
        self.namespace_manager = namespace_manager
        self._query_cache = {}  # Simple query cache

        logger.info("SPARQL executor initialized")

    def execute_query(
        self,
        query: str,
        bindings: Optional[Dict] = None,
        use_cache: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Run a SELECT query and return rows as plain dicts.

        Parameters
        ----------
        query : str
            SPARQL SELECT string.  Prefixes from the registered
            :class:`NamespaceManager` are prepended automatically.
        bindings : dict, optional
            Variable → value map passed to
            :func:`rdflib.plugins.sparql.prepareQuery` as
            ``initBindings``.  Use for any value derived from user input.
        use_cache : bool, optional
            Cache the result under ``hash(query + str(bindings))``.
            Defaults to ``False``.  Cache is invalidated automatically
            by :meth:`OntologyManager.reload_ontology` and
            :meth:`OntologyManager.clear_caches`.

        Returns
        -------
        list of dict
            One dict per result row, keys are query variable names that
            were *bound* on that row. ``rdflib.Literal`` values are
            converted to native Python via ``.toPython()``; URIs stay
            as strings. **OPTIONAL-clause variables that did not bind
            are absent from the row** (rdflib's ``row.asdict()`` behavior).
            Use ``result.get("key", default)`` to read them safely;
            never `result["key"]`.

        Raises
        ------
        Exception
            Any error from :func:`prepareQuery` or
            :meth:`rdflib.Graph.query` is re-raised after logging the
            offending query text at ERROR level.
        """
        start_time = time.time()

        # Check cache if enabled
        cache_key = None
        if use_cache:
            cache_key = hash(query + str(bindings or {}))
            if cache_key in self._query_cache:
                logger.debug(f"Query cache hit for key: {cache_key}")
                return self._query_cache[cache_key]

        try:
            # Add namespace prefixes to query
            prefixed_query = self._add_namespace_prefixes(query)

            prepared = prepareQuery(
                prefixed_query,
                initNs=self.namespace_manager.get_all_namespaces(),
            )
            results = self.graph.query(prepared, initBindings=bindings or {})

            # Process results
            processed_results = self._process_query_results(results)

            # Cache results if requested
            if use_cache and cache_key is not None:
                self._query_cache[cache_key] = processed_results

            execution_time = time.time() - start_time
            logger.debug(f"Query executed in {execution_time:.3f}s, returned {len(processed_results)} results")

            return processed_results

        except Exception as e:
            logger.error(f"SPARQL query failed: {e}")
            logger.error(f"Query was: {query}")
            raise

    def _add_namespace_prefixes(self, query: str) -> str:
        """Prepend ``PREFIX`` declarations from the namespace registry to *query*."""
        prefixes = []
        namespaces = self.namespace_manager.get_all_namespaces()

        for prefix, uri in namespaces.items():
            if prefix and uri:  # Ensure both are not None/empty
                prefixes.append(f"PREFIX {prefix}: <{uri}>")
            else:
                logger.warning(f"Skipping invalid namespace — prefix: {prefix}, uri: {uri}")

        return "\n".join(prefixes) + "\n" + query if prefixes else query

    def _process_query_results(self, results) -> List[Dict[str, Any]]:
        """Flatten every SPARQL row into a plain dict of processed values.

        Iterates ``row.asdict().items()``: keys are the variables that
        actually *bound* on the row. OPTIONAL-clause variables with no
        match are absent from the dict (NOT present-as-None) — this is
        the rdflib 7.x default and the platform-wide convention every
        caller assumes. Read OPTIONAL results with
        ``result.get("key", default)``.
        """
        processed = []

        for row in results:
            result_dict = {}
            for var_name, value in row.asdict().items():
                result_dict[var_name] = self._process_query_value(value)
            processed.append(result_dict)

        return processed

    def _process_query_value(self, value) -> Any:
        """Convert an rdflib value to native Python via ``toPython()`` with ``str()`` fallback."""
        if value is None:
            return None

        # Convert rdflib objects to strings/values
        if hasattr(value, 'toPython'):
            try:
                return value.toPython()
            except Exception:
                return str(value)

        return str(value)

    def clear_cache(self) -> None:
        """Drop every cached query result."""
        self._query_cache.clear()
        logger.debug("Query cache cleared")

    def get_cache_stats(self) -> Dict[str, int]:
        """
        Return cache occupancy counters.

        Returns
        -------
        dict
            ``{'cached_queries': int, 'cache_size_bytes': int}``.

        Notes
        -----
        ``cache_size_bytes`` is a character-count approximation via
        ``len(str(value))``, not a true byte count.  Adequate for
        logs; do not rely on it for quota enforcement.
        """
        return {
            'cached_queries': len(self._query_cache),
            'cache_size_bytes': sum(len(str(v)) for v in self._query_cache.values())
        }

    def count_triples(self) -> int:
        """Return the number of triples in the underlying graph."""
        return len(self.graph)

    def execute_ask_query(self, query: str, bindings: Optional[Dict] = None) -> bool:
        """
        Run an ``ASK`` query and return its boolean answer.

        Parameters
        ----------
        query : str
            SPARQL ASK string.  Prefixes are prepended automatically.
        bindings : dict, optional
            Variable → value map for ``initBindings``.

        Returns
        -------
        bool
            The ASK answer (``rdflib.Result.__bool__`` is delegated to
            ``askAnswer``).

        Raises
        ------
        Exception
            Re-raised after logging, same as :meth:`execute_query`.
        """
        try:
            prefixed_query = self._add_namespace_prefixes(query)
            prepared = prepareQuery(
                prefixed_query,
                initNs=self.namespace_manager.get_all_namespaces(),
            )
            result = self.graph.query(prepared, initBindings=bindings or {})
            return bool(result)
        except Exception as e:
            logger.error(f"SPARQL ASK query failed: {e}")
            raise
