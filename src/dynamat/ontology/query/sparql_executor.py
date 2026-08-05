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
import threading
import time
from typing import Any, Dict, List, Optional

from rdflib import Graph
from rdflib.plugins.sparql import prepareQuery
from rdflib.plugins.sparql.sparql import Query

from ..core import NamespaceManager

logger = logging.getLogger(__name__)

# Upper bound on distinct compiled queries held per executor.  Startup
# compiles 6; the whole GUI exercises a few dozen.  The bound only
# matters for callers that structurally interpolate into the query text
# (see the f-string hardening notes in the module docstring), which can
# otherwise mint an unbounded number of distinct strings.
_MAX_PREPARED_QUERIES = 256

# Serialises every ``prepareQuery`` call made through this module.
# ``prepareQuery`` is pyparsing underneath, and pyparsing's parse
# machinery is *not* reentrant across threads: two concurrent compiles
# raise either ``RuntimeError: dictionary changed size during iteration``
# (packrat eviction) or ``TypeError: <lambda>() missing 1 required
# positional argument`` (parse-action reentrancy).  The
# ``ParserElement.enable_packrat(None, force=True)`` call in
# ``dynamat/__main__.py`` only addresses the first of those, and only
# when the process was started through ``__main__``.  Module-level, not
# per-instance, because the races are in pyparsing's process-global
# state — separate SPARQLExecutor objects would still collide.
_PREPARE_LOCK = threading.Lock()


class SPARQLExecutor:
    """
    Execute SPARQL queries against an ontology graph with prefix injection and caching.

    Resolves every registered namespace from the injected
    :class:`NamespaceManager`, prepends them to each query string, and
    runs the query via :func:`rdflib.plugins.sparql.prepareQuery` with
    optional ``initBindings``.  Result rows are flattened to plain
    Python dicts (``rdflib.Literal.toPython()`` is used when available).

    Two independent caches live here and should not be confused:

    - **Compiled queries** (:attr:`_prepared_cache`, always on) — the
      text→algebra translation from :func:`prepareQuery`, memoised on
      the prefixed query string.  Holds no results and never goes
      stale against graph edits, so it needs no invalidation.
    - **Query results** (:attr:`_query_cache`, opt-in via
      ``use_cache=True``) — keyed by ``(query, bindings)``.  These *do*
      go stale when the graph changes;
      :class:`~dynamat.ontology.manager.OntologyManager` clears them
      from :meth:`reload_ontology` and :meth:`clear_caches`, so ad-hoc
      callers do not normally need to invalidate by hand.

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
        Hash(query + bindings) → processed result list.  Opt-in.
    _prepared_cache : dict
        Prefixed query text → compiled
        :class:`rdflib.plugins.sparql.sparql.Query`.  Always on, bounded
        at :data:`_MAX_PREPARED_QUERIES`; writes guarded by
        :data:`_PREPARE_LOCK`.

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

        # Compiled-query memo — see :meth:`_prepare`.  Writes are guarded
        # by the module-level ``_PREPARE_LOCK``; reads are lock-free.
        self._prepared_cache: Dict[str, Query] = {}
        self._prepared_hits = 0
        self._prepared_misses = 0

        logger.info("SPARQL executor initialized")

    def _prepare(self, query: str) -> Query:
        """
        Prefix *query* and compile it, reusing a previously compiled form when possible.

        :func:`prepareQuery` is pure text→algebra translation and by far
        the dominant cost of a short query against this graph: roughly
        20-50 ms to compile versus single-digit ms to evaluate.  The GUI
        re-issues a handful of query strings many times over (form
        building alone compiled 6 distinct strings 124 times before this
        cache existed), so the compiled form is memoised and only the
        evaluation is repeated.

        Parameters
        ----------
        query : str
            Raw SPARQL string, without prefix declarations.

        Returns
        -------
        rdflib.plugins.sparql.sparql.Query
            Compiled query, safe to hand to :meth:`rdflib.Graph.query`
            with any ``initBindings`` — bindings are applied per
            evaluation and are not baked into the compiled algebra.

        Notes
        -----
        The cache key is the *prefixed* query text, which makes the
        namespace registry part of the key: if
        :meth:`NamespaceManager.get_all_namespaces` ever returns a
        different table, the prefix block changes and the entry misses
        rather than going stale.  ``initNs`` is drawn from that same
        table, so it cannot drift from the key independently.

        The compiled algebra is graph-independent, so entries stay valid
        across graph swaps; :meth:`OntologyManager.reload_ontology`
        replaces the whole executor anyway.

        Compilation happens under :data:`_PREPARE_LOCK` because
        :func:`prepareQuery` is not thread-safe (see that constant).
        The cache-hit path stays lock-free, so once a query is warm the
        lock is never taken — which is also what makes serialising
        compiles affordable.
        """
        prefixed_query = self._add_namespace_prefixes(query)

        cached = self._prepared_cache.get(prefixed_query)
        if cached is not None:
            self._prepared_hits += 1
            return cached

        with _PREPARE_LOCK:
            # Re-check: another thread may have compiled this exact
            # query while we waited for the lock.
            cached = self._prepared_cache.get(prefixed_query)
            if cached is not None:
                self._prepared_hits += 1
                return cached

            prepared = prepareQuery(
                prefixed_query,
                initNs=self.namespace_manager.get_all_namespaces(),
            )

            # Bounded, FIFO by insertion order.  The pop and the
            # iteration feeding it are both under the lock — an unlocked
            # ``next(iter(cache))`` eviction is itself the race that
            # broke pyparsing's packrat cache under a QThread (see the
            # ParserElement note in ``dynamat/__main__.py``).
            if len(self._prepared_cache) >= _MAX_PREPARED_QUERIES:
                self._prepared_cache.pop(next(iter(self._prepared_cache)), None)
            self._prepared_cache[prefixed_query] = prepared
            self._prepared_misses += 1

        return prepared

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
            # Prefix + compile (memoised — see :meth:`_prepare`)
            prepared = self._prepare(query)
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
        """
        Drop every cached query *result*.

        Leaves the compiled-query cache alone: compiled algebra is
        graph-independent, so it cannot go stale the way results can.
        Use :meth:`clear_prepared_cache` for that one.
        """
        self._query_cache.clear()
        logger.debug("Query cache cleared")

    def clear_prepared_cache(self) -> None:
        """
        Drop every compiled query and reset the hit/miss counters.

        Rarely needed — entries stay correct across graph edits and the
        namespace table is part of the cache key.  Provided for tests
        and for callers measuring compile cost from a known-cold state.
        """
        with _PREPARE_LOCK:
            self._prepared_cache.clear()
            self._prepared_hits = 0
            self._prepared_misses = 0
        logger.debug("Prepared-query cache cleared")

    def get_cache_stats(self) -> Dict[str, int]:
        """
        Return cache occupancy counters.

        Returns
        -------
        dict
            ``cached_queries`` / ``cache_size_bytes`` describe the
            opt-in result cache; ``prepared_queries``,
            ``prepared_hits``, and ``prepared_misses`` describe the
            always-on compiled-query cache.

        Notes
        -----
        ``cache_size_bytes`` is a character-count approximation via
        ``len(str(value))``, not a true byte count.  Adequate for
        logs; do not rely on it for quota enforcement.  It covers the
        result cache only.
        """
        return {
            'cached_queries': len(self._query_cache),
            'cache_size_bytes': sum(len(str(v)) for v in self._query_cache.values()),
            'prepared_queries': len(self._prepared_cache),
            'prepared_hits': self._prepared_hits,
            'prepared_misses': self._prepared_misses,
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
            prepared = self._prepare(query)
            result = self.graph.query(prepared, initBindings=bindings or {})
            return bool(result)
        except Exception as e:
            logger.error(f"SPARQL ASK query failed: {e}")
            raise
