"""Unit tests for dynamat.ontology.query.sparql_executor.

SPARQLExecutor is the lowest SPARQL layer in the platform — every
DomainQueries / InstanceQueryBuilder call eventually lands here. Tests
exercise the deterministic surface against tiny in-memory graphs:
prefix injection, result-value flattening (rdflib → native Python),
``initBindings`` parameterisation, the opt-in cache, error path, and
ASK queries.

Validates that:
- SELECT returns rows as plain dicts with native-Python values
  (``Literal.toPython()`` for typed literals, ``str()`` for URIs/BNodes).
- Prefixes from the injected NamespaceManager are auto-prepended so
  queries can use ``dyn:Foo`` without an explicit ``PREFIX`` line.
- ``initBindings`` parameterises queries — the executor is the
  injection-safe boundary the platform funnels user values through.
- The opt-in cache (``use_cache=True``) stores by ``hash(query + bindings)``
  and is cleared by ``clear_cache()``.
- The always-on compiled-query cache compiles each distinct query text
  once, is shared by SELECT and ASK, survives ``clear_cache()``, stays
  bounded, and — the precondition for memoising at all — keeps
  answering different ``initBindings`` differently.
- ASK queries return the boolean answer.
- Malformed SPARQL raises after logging.
- ``count_triples`` and ``get_cache_stats`` report accurate counters.
"""

from datetime import date

import pytest
from rdflib import Graph, Literal, URIRef, BNode
from rdflib.namespace import RDF, XSD

from dynamat.ontology.core import NamespaceManager
from dynamat.ontology.query import sparql_executor as sparql_executor_module
from dynamat.ontology.query.sparql_executor import SPARQLExecutor


# ============================================================================
# Fixtures
# ============================================================================

DYN_NS = "https://dynamat.utep.edu/ontology#"


@pytest.fixture
def empty_graph() -> Graph:
    return Graph()


@pytest.fixture
def small_graph() -> Graph:
    """Three specimens with mixed literal types — exercises type conversion."""
    g = Graph()
    DYN = NamespaceManager().DYN
    # spec1: integer, float, string, date, boolean
    s1 = URIRef(DYN["Spec1"])
    g.add((s1, RDF.type, URIRef(DYN["Specimen"])))
    g.add((s1, URIRef(DYN["hasOriginalLength"]), Literal(10, datatype=XSD.integer)))
    g.add((s1, URIRef(DYN["hasMass"]), Literal(3.14, datatype=XSD.double)))
    g.add((s1, URIRef(DYN["hasLabel"]), Literal("Spec1Label")))
    g.add((s1, URIRef(DYN["hasTestDate"]), Literal("2025-01-15", datatype=XSD.date)))
    g.add((s1, URIRef(DYN["isCalibrated"]), Literal(True, datatype=XSD.boolean)))
    # spec2: minimal triple
    s2 = URIRef(DYN["Spec2"])
    g.add((s2, RDF.type, URIRef(DYN["Specimen"])))
    g.add((s2, URIRef(DYN["hasOriginalLength"]), Literal(20, datatype=XSD.integer)))
    # spec3: another minimal triple
    s3 = URIRef(DYN["Spec3"])
    g.add((s3, RDF.type, URIRef(DYN["Specimen"])))
    g.add((s3, URIRef(DYN["hasOriginalLength"]), Literal(30, datatype=XSD.integer)))
    return g


@pytest.fixture
def nm() -> NamespaceManager:
    return NamespaceManager()


@pytest.fixture
def executor(small_graph, nm) -> SPARQLExecutor:
    return SPARQLExecutor(small_graph, nm)


@pytest.fixture
def empty_executor(empty_graph, nm) -> SPARQLExecutor:
    return SPARQLExecutor(empty_graph, nm)


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_stores_graph(self, small_graph, nm):
        ex = SPARQLExecutor(small_graph, nm)
        assert ex.graph is small_graph

    def test_stores_namespace_manager(self, small_graph, nm):
        ex = SPARQLExecutor(small_graph, nm)
        assert ex.namespace_manager is nm

    def test_starts_with_empty_cache(self, executor):
        assert executor._query_cache == {}


# ============================================================================
# execute_query — basic SELECT behavior
# ============================================================================

class TestExecuteQuery:

    def test_returns_list_of_dicts(self, executor):
        rows = executor.execute_query(
            "SELECT ?s WHERE { ?s a dyn:Specimen }"
        )
        assert isinstance(rows, list)
        assert all(isinstance(r, dict) for r in rows)

    def test_finds_all_specimens(self, executor):
        rows = executor.execute_query(
            "SELECT ?s WHERE { ?s a dyn:Specimen }"
        )
        assert len(rows) == 3

    def test_empty_result_returns_empty_list(self, executor):
        rows = executor.execute_query(
            "SELECT ?s WHERE { ?s a dyn:NonexistentClass }"
        )
        assert rows == []

    def test_row_keys_are_query_var_names(self, executor):
        rows = executor.execute_query(
            "SELECT ?s ?len WHERE { ?s dyn:hasOriginalLength ?len }"
        )
        assert all(set(r.keys()) == {"s", "len"} for r in rows)


# ============================================================================
# Prefix injection — queries use prefixed forms without an explicit PREFIX line
# ============================================================================

class TestPrefixInjection:

    def test_dyn_prefix_resolves(self, executor):
        """A query using ``dyn:Specimen`` finds matches with no explicit
        PREFIX declaration — the executor must inject it."""
        rows = executor.execute_query("SELECT ?s WHERE { ?s a dyn:Specimen }")
        assert len(rows) == 3

    def test_rdf_prefix_resolves(self, executor):
        rows = executor.execute_query("SELECT ?s WHERE { ?s rdf:type dyn:Specimen }")
        assert len(rows) == 3

    def test_user_query_can_still_declare_prefix(self, executor):
        """Caller-declared PREFIX lines coexist with auto-injected ones."""
        rows = executor.execute_query(
            "PREFIX foo: <http://example.org/>\n"
            "SELECT ?s WHERE { ?s a dyn:Specimen }"
        )
        assert len(rows) == 3


# ============================================================================
# Result value conversion (toPython + str fallback)
# ============================================================================

class TestResultValueConversion:

    def test_integer_literal_to_int(self, executor):
        rows = executor.execute_query(
            "SELECT ?len WHERE { dyn:Spec1 dyn:hasOriginalLength ?len }"
        )
        assert rows[0]["len"] == 10
        assert isinstance(rows[0]["len"], int)

    def test_double_literal_to_float(self, executor):
        rows = executor.execute_query(
            "SELECT ?m WHERE { dyn:Spec1 dyn:hasMass ?m }"
        )
        assert rows[0]["m"] == pytest.approx(3.14)
        assert isinstance(rows[0]["m"], float)

    def test_string_literal_stays_str(self, executor):
        rows = executor.execute_query(
            "SELECT ?l WHERE { dyn:Spec1 dyn:hasLabel ?l }"
        )
        assert rows[0]["l"] == "Spec1Label"
        assert isinstance(rows[0]["l"], str)

    def test_date_literal_to_date(self, executor):
        rows = executor.execute_query(
            "SELECT ?d WHERE { dyn:Spec1 dyn:hasTestDate ?d }"
        )
        assert rows[0]["d"] == date(2025, 1, 15)
        assert isinstance(rows[0]["d"], date)

    def test_boolean_literal_to_bool(self, executor):
        rows = executor.execute_query(
            "SELECT ?b WHERE { dyn:Spec1 dyn:isCalibrated ?b }"
        )
        assert rows[0]["b"] is True

    def test_uri_value_to_str(self, executor):
        rows = executor.execute_query(
            "SELECT ?s WHERE { ?s a dyn:Specimen } ORDER BY ?s LIMIT 1"
        )
        assert isinstance(rows[0]["s"], str)
        assert rows[0]["s"].startswith(DYN_NS)

    def test_bnode_value_serialised(self, small_graph, nm):
        """BNodes flatten via ``toPython()`` → str (a stable identifier)."""
        s = URIRef(DYN_NS + "WithBNode")
        bnode = BNode()
        small_graph.add((s, RDF.type, URIRef(DYN_NS + "Specimen")))
        small_graph.add((s, URIRef(DYN_NS + "hasBlank"), bnode))
        ex = SPARQLExecutor(small_graph, nm)
        rows = ex.execute_query(
            "SELECT ?b WHERE { dyn:WithBNode dyn:hasBlank ?b }"
        )
        assert rows[0]["b"] is not None
        # toPython() on BNode returns the node id as str
        assert isinstance(rows[0]["b"], str)

    def test_optional_missing_var_is_omitted(self, executor):
        """OPTIONAL clause with no match: rdflib's ``row.asdict()`` drops
        the unbound variable entirely (does NOT include it as ``None``).
        The executor faithfully forwards this — read OPTIONAL variables
        with ``result.get('key', default)`` and never ``result['key']``.

        This is a load-bearing convention. ~20 callers across
        ``query/`` and ``schema/`` use ``.get(key, default)`` and rely
        on the default being returned when the key is absent.  Wiring
        the executor to surface unbound vars as ``None`` would change
        ``.get(key, 999)`` from "returns 999" to "returns None", which
        breaks downstream conversions like ``int(result.get('groupOrder',
        999))``. See ``query/README.md`` Notes section.

        Spec1 has hasLabel; Spec2/Spec3 do not."""
        rows = executor.execute_query(
            "SELECT ?s ?l WHERE { "
            "  ?s a dyn:Specimen . "
            "  OPTIONAL { ?s dyn:hasLabel ?l } "
            "}"
        )
        spec1 = next(r for r in rows if r["s"].endswith("Spec1"))
        spec2 = next(r for r in rows if r["s"].endswith("Spec2"))
        # Bound var present
        assert spec1["l"] == "Spec1Label"
        # Unbound var absent — not present-as-None
        assert "l" not in spec2


# ============================================================================
# initBindings — parameterised queries (the injection-safe boundary)
# ============================================================================

class TestBindings:

    def test_uri_binding_substitutes(self, executor):
        rows = executor.execute_query(
            "SELECT ?len WHERE { ?s dyn:hasOriginalLength ?len }",
            bindings={"s": URIRef(DYN_NS + "Spec1")},
        )
        assert len(rows) == 1
        assert rows[0]["len"] == 10

    def test_literal_binding_substitutes(self, executor):
        rows = executor.execute_query(
            "SELECT ?s WHERE { ?s dyn:hasOriginalLength ?len }",
            bindings={"len": Literal(20, datatype=XSD.integer)},
        )
        assert len(rows) == 1
        assert rows[0]["s"].endswith("Spec2")

    def test_bindings_none_works_like_no_bindings(self, executor):
        rows_a = executor.execute_query(
            "SELECT ?s WHERE { ?s a dyn:Specimen }"
        )
        rows_b = executor.execute_query(
            "SELECT ?s WHERE { ?s a dyn:Specimen }",
            bindings=None,
        )
        assert len(rows_a) == len(rows_b) == 3

    def test_bindings_treat_payload_as_value_not_syntax(self, executor):
        """Injection-safety contract: a binding value containing SPARQL
        syntax is bound as a literal, not parsed as additional query text.
        Equivalent to parameterised queries in SQL."""
        malicious = "Spec1 } UNION { ?s a dyn:Specimen"
        rows = executor.execute_query(
            "SELECT ?s WHERE { ?s dyn:hasLabel ?l }",
            bindings={"l": Literal(malicious)},
        )
        # No specimen has that label → zero rows, no injection
        assert rows == []


# ============================================================================
# Caching (opt-in via use_cache=True)
# ============================================================================

class TestCache:

    def test_default_does_not_cache(self, executor):
        executor.execute_query("SELECT ?s WHERE { ?s a dyn:Specimen }")
        assert len(executor._query_cache) == 0

    def test_use_cache_true_stores_result(self, executor):
        executor.execute_query(
            "SELECT ?s WHERE { ?s a dyn:Specimen }", use_cache=True
        )
        assert len(executor._query_cache) == 1

    def test_cache_hit_returns_same_rows(self, executor):
        q = "SELECT ?s WHERE { ?s a dyn:Specimen }"
        first = executor.execute_query(q, use_cache=True)
        second = executor.execute_query(q, use_cache=True)
        # Cache returns the same object reference
        assert first is second

    def test_different_bindings_produce_different_cache_entries(self, executor):
        q = "SELECT ?len WHERE { ?s dyn:hasOriginalLength ?len }"
        executor.execute_query(q, bindings={"s": URIRef(DYN_NS + "Spec1")}, use_cache=True)
        executor.execute_query(q, bindings={"s": URIRef(DYN_NS + "Spec2")}, use_cache=True)
        assert len(executor._query_cache) == 2

    def test_clear_cache_empties_it(self, executor):
        executor.execute_query("SELECT ?s WHERE { ?s a dyn:Specimen }", use_cache=True)
        assert len(executor._query_cache) == 1
        executor.clear_cache()
        assert executor._query_cache == {}


# ============================================================================
# Error path
# ============================================================================

class TestErrorHandling:

    def test_malformed_select_raises(self, executor):
        with pytest.raises(Exception):
            executor.execute_query("SELECT ?s WHERE { malformed }")

    def test_malformed_ask_raises(self, executor):
        with pytest.raises(Exception):
            executor.execute_ask_query("ASK WHERE { malformed }")

    def test_failed_query_not_cached(self, executor):
        with pytest.raises(Exception):
            executor.execute_query(
                "SELECT ?s WHERE { malformed }", use_cache=True
            )
        assert executor._query_cache == {}


# ============================================================================
# execute_ask_query
# ============================================================================

class TestExecuteAskQuery:

    def test_ask_true(self, executor):
        result = executor.execute_ask_query("ASK { ?s a dyn:Specimen }")
        assert result is True

    def test_ask_false(self, executor):
        result = executor.execute_ask_query(
            "ASK { ?s a dyn:DefinitelyNotAClass }"
        )
        assert result is False

    def test_ask_with_bindings(self, executor):
        result = executor.execute_ask_query(
            "ASK { ?s dyn:hasOriginalLength ?len }",
            bindings={"s": URIRef(DYN_NS + "Spec1")},
        )
        assert result is True

    def test_ask_bindings_no_match_is_false(self, executor):
        result = executor.execute_ask_query(
            "ASK { ?s dyn:hasOriginalLength ?len }",
            bindings={"s": URIRef(DYN_NS + "NonExistent")},
        )
        assert result is False

    def test_ask_uses_prefix_injection(self, executor):
        # No explicit PREFIX line; relies on injected dyn:
        assert executor.execute_ask_query("ASK { ?s a dyn:Specimen }") is True


# ============================================================================
# count_triples
# ============================================================================

class TestCountTriples:

    def test_empty_graph(self, empty_executor):
        assert empty_executor.count_triples() == 0

    def test_non_empty_matches_graph_len(self, executor, small_graph):
        assert executor.count_triples() == len(small_graph)


# ============================================================================
# get_cache_stats
# ============================================================================

class TestGetCacheStats:

    def test_empty_cache_zero_counters(self, executor):
        stats = executor.get_cache_stats()
        assert stats == {
            "cached_queries": 0,
            "cache_size_bytes": 0,
            "prepared_queries": 0,
            "prepared_hits": 0,
            "prepared_misses": 0,
        }

    def test_after_cached_query(self, executor):
        executor.execute_query(
            "SELECT ?s WHERE { ?s a dyn:Specimen }", use_cache=True
        )
        stats = executor.get_cache_stats()
        assert stats["cached_queries"] == 1
        assert stats["cache_size_bytes"] > 0

    def test_counters_reflect_multiple_entries(self, executor):
        executor.execute_query(
            "SELECT ?s WHERE { ?s a dyn:Specimen }", use_cache=True
        )
        executor.execute_query(
            "SELECT ?len WHERE { ?s dyn:hasOriginalLength ?len }",
            use_cache=True,
        )
        assert executor.get_cache_stats()["cached_queries"] == 2

    def test_stats_keys_exact(self, executor):
        stats = executor.get_cache_stats()
        assert set(stats) == {
            "cached_queries",
            "cache_size_bytes",
            "prepared_queries",
            "prepared_hits",
            "prepared_misses",
        }


# ============================================================================
# prepared-query cache
# ============================================================================

class TestPreparedQueryCache:
    """The always-on compiled-query memo behind :meth:`SPARQLExecutor._prepare`.

    Distinct from the opt-in *result* cache exercised above: this one
    holds text→algebra translations, is never disabled, and must not
    change any caller-visible result.
    """

    QUERY = "SELECT ?s WHERE { ?s a dyn:Specimen }"

    def test_repeated_query_compiles_once(self, executor):
        for _ in range(4):
            executor.execute_query(self.QUERY)
        stats = executor.get_cache_stats()
        assert stats["prepared_misses"] == 1
        assert stats["prepared_hits"] == 3
        assert stats["prepared_queries"] == 1

    def test_distinct_queries_compile_separately(self, executor):
        executor.execute_query(self.QUERY)
        executor.execute_query("SELECT ?len WHERE { ?s dyn:hasOriginalLength ?len }")
        assert executor.get_cache_stats()["prepared_queries"] == 2

    def test_ask_queries_share_the_cache(self, executor):
        executor.execute_ask_query("ASK { ?s a dyn:Specimen }")
        executor.execute_ask_query("ASK { ?s a dyn:Specimen }")
        stats = executor.get_cache_stats()
        assert stats["prepared_misses"] == 1
        assert stats["prepared_hits"] == 1

    def test_reuse_across_different_bindings_is_correct(self, executor):
        """A reused compiled query must not bake in the first call's bindings.

        This is the correctness precondition for memoising at all: rdflib
        applies ``initBindings`` per evaluation, so one compiled algebra
        has to keep answering different bindings differently. The fixture
        graph gives Spec1/2/3 lengths 10/20/30, so each binding must
        select exactly one distinct subject.
        """
        query = "SELECT ?s WHERE { ?s dyn:hasOriginalLength ?len }"
        lengths = (10, 20, 30)

        first = {
            v: executor.execute_query(
                query, bindings={"len": Literal(v, datatype=XSD.integer)}
            )
            for v in lengths
        }

        assert executor.get_cache_stats()["prepared_queries"] == 1
        assert [len(rows) for rows in first.values()] == [1, 1, 1]
        assert len({rows[0]["s"] for rows in first.values()}) == 3

        for v in lengths:
            repeat = executor.execute_query(
                query, bindings={"len": Literal(v, datatype=XSD.integer)}
            )
            assert repeat == first[v]

    def test_clear_prepared_cache_resets_counters(self, executor):
        executor.execute_query(self.QUERY)
        executor.clear_prepared_cache()
        stats = executor.get_cache_stats()
        assert stats == {**stats, "prepared_queries": 0,
                         "prepared_hits": 0, "prepared_misses": 0}

    def test_clear_cache_leaves_prepared_cache_intact(self, executor):
        """Result cache and compiled cache invalidate independently.

        Compiled algebra is graph-independent, so ``clear_cache`` (which
        exists to drop *stale results*) must not throw it away.
        """
        executor.execute_query(self.QUERY, use_cache=True)
        executor.clear_cache()
        stats = executor.get_cache_stats()
        assert stats["cached_queries"] == 0
        assert stats["prepared_queries"] == 1

    def test_cache_is_bounded(self, executor, monkeypatch):
        monkeypatch.setattr(sparql_executor_module, "_MAX_PREPARED_QUERIES", 3)
        for i in range(8):
            executor.execute_query(f"SELECT ?s{i} WHERE {{ ?s{i} a dyn:Specimen }}")
        assert executor.get_cache_stats()["prepared_queries"] <= 3

    def test_concurrent_use_is_safe(self, executor):
        """Compile + evict + evaluate from several threads at once.

        The GUI issues ontology SPARQL on the main thread while the
        calibration Export page runs SHACL validation on a ``QThread``,
        so this path really is concurrent in production.

        ``prepareQuery`` is pyparsing underneath and is **not**
        thread-safe: unguarded, six concurrent compilers raise
        ``RuntimeError: dictionary changed size during iteration``
        (packrat eviction) or ``TypeError: <lambda>() missing 1
        required positional argument`` (parse-action reentrancy).
        ``_PREPARE_LOCK`` serialises compilation to make this safe.
        Distinct query texts per iteration force real compiles rather
        than cache hits, and exceed ``_MAX_PREPARED_QUERIES`` so the
        eviction path runs under contention too.
        """
        import threading

        monkey_max = 8
        original_max = sparql_executor_module._MAX_PREPARED_QUERIES
        sparql_executor_module._MAX_PREPARED_QUERIES = monkey_max
        errors: list[BaseException] = []

        def worker(n: int) -> None:
            try:
                for i in range(25):
                    executor.execute_query(
                        f"SELECT ?s WHERE {{ ?s a dyn:Specimen }} # {(n + i) % 12}"
                    )
            except BaseException as exc:  # noqa: BLE001 - reported, not swallowed
                errors.append(exc)

        try:
            threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            sparql_executor_module._MAX_PREPARED_QUERIES = original_max

        assert not errors, f"concurrent access raised: {errors[:3]}"
