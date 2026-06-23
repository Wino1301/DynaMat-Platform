"""Unit tests for dynamat.ontology.core.namespace_manager.

NamespaceManager is the single platform-wide prefix registry. Consumed by
every reader and writer in the platform; bugs here cascade widely. Tests
exercise the deterministic surface (prefix table, URI resolution branches,
local-name extraction, URI-shape heuristic) and the one stateful method
(graph binding).

Validates that:
- All 16 canonical prefixes are registered with the exact base URIs the
  platform commits to (regressions here break TTL writers and SPARQL).
- Attribute aliases (``DYN``, ``QUDT``, ...) mirror the dict entries.
- ``resolve_prefixed_uri`` covers full-URI passthrough, prefix expansion,
  unknown-prefix passthrough, and bare-name → ``dyn:`` default.
- ``extract_local_name`` handles all three URI shapes (fragment, path,
  prefixed) and returns input unchanged when no separator is present.
- ``looks_like_uri`` matches ``#``/``/`` shapes and rejects prefixed forms
  and empty input.
- ``setup_graph_namespaces`` binds every registered prefix onto a graph.
- ``get_all_namespaces`` merges graph bindings on top of the registry
  (graph wins on collision) and returns a copy when no graph is bound.
"""

import pytest
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, OWL, XSD

from dynamat.ontology.core.namespace_manager import NamespaceManager


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def nm() -> NamespaceManager:
    """Fresh NamespaceManager with no graph."""
    return NamespaceManager()


@pytest.fixture
def nm_with_graph() -> NamespaceManager:
    """NamespaceManager constructed with a graph carrying custom bindings.

    Graph is left empty (no triples) deliberately — exercises the
    ``is not None`` check in ``get_all_namespaces`` so the merge fires
    regardless of triple count.
    """
    g = Graph()
    g.bind("ex", Namespace("http://example.org/"))
    # rdflib auto-binds many prefixes; force-replace dyn to test merge precedence
    g.bind("dyn", Namespace("http://override.example/dyn#"),
           override=True, replace=True)
    return NamespaceManager(graph=g)


CANONICAL_PREFIXES = {
    "dyn":  "https://dynamat.utep.edu/ontology#",
    "gui":  "https://dynamat.utep.edu/ontology/gui#",
    "qudt": "http://qudt.org/schema/qudt/",
    "unit": "http://qudt.org/vocab/unit/",
    "qkdv": "http://qudt.org/vocab/quantitykind/",
    "sh":   "http://www.w3.org/ns/shacl#",
    "dc":   "http://purl.org/dc/terms/",
    "prov": "http://www.w3.org/ns/prov#",
    "dce":  "http://purl.org/dc/elements/1.1/",
    "dqv":  "http://www.w3.org/ns/dqv#",
    "oa":   "http://www.w3.org/ns/oa#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
}


# ============================================================================
# Construction & registry
# ============================================================================

class TestConstruction:
    """Verify the prefix registry is populated correctly at construction."""

    def test_default_no_graph(self, nm):
        assert nm.graph is None

    def test_with_graph_stored(self):
        g = Graph()
        manager = NamespaceManager(graph=g)
        assert manager.graph is g

    def test_all_canonical_prefixes_registered(self, nm):
        for prefix in CANONICAL_PREFIXES:
            assert prefix in nm.namespaces, f"Missing prefix: {prefix}"

    def test_stdlib_prefixes_registered(self, nm):
        for prefix in ("rdf", "rdfs", "owl", "xsd"):
            assert prefix in nm.namespaces

    def test_no_unexpected_prefixes(self, nm):
        expected = set(CANONICAL_PREFIXES) | {"rdf", "rdfs", "owl", "xsd"}
        assert set(nm.namespaces) == expected

    @pytest.mark.parametrize("prefix,base", list(CANONICAL_PREFIXES.items()))
    def test_canonical_uri_exact(self, nm, prefix, base):
        assert str(nm.namespaces[prefix]) == base

    def test_stdlib_namespaces_are_rdflib_objects(self, nm):
        assert nm.namespaces["rdf"] is RDF
        assert nm.namespaces["rdfs"] is RDFS
        assert nm.namespaces["owl"] is OWL
        assert nm.namespaces["xsd"] is XSD


class TestAttributeAliases:
    """Attribute aliases (DYN, QUDT, ...) must mirror the dict entries."""

    @pytest.mark.parametrize("attr,prefix", [
        ("DYN", "dyn"), ("GUI", "gui"), ("QUDT", "qudt"), ("UNIT", "unit"),
        ("QKDV", "qkdv"), ("SH", "sh"), ("DC", "dc"), ("PROV", "prov"),
        ("DC_ELEMENTS", "dce"), ("DQV", "dqv"), ("OA", "oa"), ("SKOS", "skos"),
    ])
    def test_attribute_matches_dict(self, nm, attr, prefix):
        assert getattr(nm, attr) is nm.namespaces[prefix]


# ============================================================================
# get_namespace
# ============================================================================

class TestGetNamespace:

    def test_known_prefix(self, nm):
        assert nm.get_namespace("dyn") is nm.DYN

    def test_stdlib_prefix(self, nm):
        assert nm.get_namespace("xsd") is XSD

    def test_unknown_prefix_raises_key_error(self, nm):
        with pytest.raises(KeyError, match="not found"):
            nm.get_namespace("nonexistent")


# ============================================================================
# Single-namespace getters
# ============================================================================

class TestSingleNamespaceGetters:
    """Trivial convenience getters — assert they return the matching attribute."""

    def test_get_dyn(self, nm):
        assert nm.get_dyn_namespace() is nm.DYN

    def test_get_qudt(self, nm):
        assert nm.get_qudt_namespace() is nm.QUDT

    def test_get_unit(self, nm):
        assert nm.get_unit_namespace() is nm.UNIT

    def test_get_quantity_kind(self, nm):
        assert nm.get_quantity_kind_namespace() is nm.QKDV

    def test_get_shapes(self, nm):
        assert nm.get_shapes_namespace() is nm.SH


# ============================================================================
# get_all_namespaces
# ============================================================================

class TestGetAllNamespaces:

    def test_without_graph_returns_copy(self, nm):
        result = nm.get_all_namespaces()
        assert set(result) == set(nm.namespaces)
        # Must be a copy — mutating result must not affect nm.namespaces
        result["bogus"] = Namespace("http://bogus/")
        assert "bogus" not in nm.namespaces

    def test_with_graph_merges_bindings(self, nm_with_graph):
        result = nm_with_graph.get_all_namespaces()
        # Graph's "ex" binding must appear in the merged map
        assert "ex" in result
        assert str(result["ex"]) == "http://example.org/"

    def test_graph_wins_on_prefix_collision(self, nm_with_graph):
        """Graph bindings take precedence over the registry on the same prefix."""
        result = nm_with_graph.get_all_namespaces()
        # Graph's override of dyn: must beat the registry's canonical value
        assert str(result["dyn"]) == "http://override.example/dyn#"

    def test_with_empty_graph_still_merges(self):
        """REGRESSION GUARD: empty (zero-triple) graph must still merge.

        ``rdflib.Graph.__bool__`` returns False on empty graphs, which used
        to make ``if self.graph:`` silently skip the merge. The guard
        (commit fixing this) is the explicit ``is not None`` check.
        """
        g = Graph()
        g.bind("ex", Namespace("http://example.org/"))
        # Graph stays empty — no triples added
        nm = NamespaceManager(graph=g)
        result = nm.get_all_namespaces()
        # Must merge even though the graph is empty
        assert "ex" in result
        assert str(result["ex"]) == "http://example.org/"


# ============================================================================
# setup_graph_namespaces
# ============================================================================

class TestSetupGraphNamespaces:
    """rdflib 7.x auto-binds ~29 default namespaces on ``Graph()`` (including
    ``dc → dcelements``). The source calls ``g.bind(prefix, ns,
    override=True, replace=True)`` so our canonical bindings win on every
    prefix — none get auto-renamed to ``dc1``/etc. These tests pin that
    contract; weakening either flag would silently change serialized TTL
    prefix labels.
    """

    def test_all_canonical_prefixes_bound_under_canonical_label(self, nm):
        """Every prefix in CANONICAL_PREFIXES must bind under its exact name."""
        g = Graph()
        nm.setup_graph_namespaces(g)
        bound = dict(g.namespaces())
        for prefix, base in CANONICAL_PREFIXES.items():
            assert prefix in bound, f"Prefix {prefix!r} not bound on graph"
            assert str(bound[prefix]) == base, (
                f"Prefix {prefix!r} bound to wrong URI: {bound[prefix]!r} "
                f"(expected {base!r}). rdflib likely auto-renamed — check "
                f"override/replace flags in setup_graph_namespaces."
            )

    def test_stdlib_prefixes_present(self, nm):
        g = Graph()
        nm.setup_graph_namespaces(g)
        bound = dict(g.namespaces())
        for prefix in ("rdf", "rdfs", "owl", "xsd"):
            assert prefix in bound

    def test_dc_binds_to_dcterms_not_dcelements(self, nm):
        """REGRESSION GUARD: rdflib's default ``dc → dcelements`` must be
        overridden by our canonical ``dc → dcterms``. Without
        ``override=True, replace=True`` rdflib silently creates ``dc1``
        and serialized TTLs emit ``dc1:source`` instead of ``dc:source``.
        Important for the consensus module which writes ``dc:source``
        provenance to QuantityValue BNodes.
        """
        g = Graph()
        nm.setup_graph_namespaces(g)
        bound = dict(g.namespaces())
        assert str(bound["dc"]) == "http://purl.org/dc/terms/"
        # dc1 must NOT exist — its presence means the override silently failed
        assert "dc1" not in bound

    def test_idempotent(self, nm):
        g = Graph()
        nm.setup_graph_namespaces(g)
        nm.setup_graph_namespaces(g)  # second call must not raise
        bound = dict(g.namespaces())
        assert "dyn" in bound
        # And still no auto-renamed siblings after the second pass
        assert "dc1" not in bound


# ============================================================================
# resolve_prefixed_uri
# ============================================================================

class TestResolvePrefixedUri:

    def test_full_http_passthrough(self, nm):
        result = nm.resolve_prefixed_uri("http://example.org/foo")
        assert result == URIRef("http://example.org/foo")

    def test_full_https_passthrough(self, nm):
        result = nm.resolve_prefixed_uri("https://example.org/foo")
        assert result == URIRef("https://example.org/foo")

    def test_dyn_prefix_expansion(self, nm):
        result = nm.resolve_prefixed_uri("dyn:Specimen")
        assert result == URIRef("https://dynamat.utep.edu/ontology#Specimen")

    def test_unit_prefix_expansion(self, nm):
        result = nm.resolve_prefixed_uri("unit:MilliM")
        assert result == URIRef("http://qudt.org/vocab/unit/MilliM")

    def test_qkdv_prefix_expansion(self, nm):
        result = nm.resolve_prefixed_uri("qkdv:Length")
        assert result == URIRef("http://qudt.org/vocab/quantitykind/Length")

    def test_gui_prefix_expansion(self, nm):
        result = nm.resolve_prefixed_uri("gui:hasDisplayName")
        assert result == URIRef("https://dynamat.utep.edu/ontology/gui#hasDisplayName")

    def test_unknown_prefix_passthrough(self, nm):
        """Unknown prefixes return an opaque URIRef of the input string."""
        result = nm.resolve_prefixed_uri("foo:bar")
        assert result == URIRef("foo:bar")

    def test_bare_name_defaults_to_dyn(self, nm):
        result = nm.resolve_prefixed_uri("Specimen")
        assert result == URIRef("https://dynamat.utep.edu/ontology#Specimen")

    def test_colon_in_local_part_splits_once(self, nm):
        """`a:b:c` must split into prefix=a, local=b:c — uses split(':', 1)."""
        result = nm.resolve_prefixed_uri("dyn:weird:name")
        assert result == URIRef("https://dynamat.utep.edu/ontology#weird:name")


# ============================================================================
# extract_local_name (static)
# ============================================================================

class TestExtractLocalName:

    def test_fragment_form(self):
        assert NamespaceManager.extract_local_name(
            "https://dynamat.utep.edu/ontology#Specimen"
        ) == "Specimen"

    def test_path_style_url(self):
        assert NamespaceManager.extract_local_name(
            "http://qudt.org/vocab/unit/MilliM"
        ) == "MilliM"

    def test_qkdv_path(self):
        assert NamespaceManager.extract_local_name(
            "http://qudt.org/vocab/quantitykind/Length"
        ) == "Length"

    def test_prefixed_short_form(self):
        assert NamespaceManager.extract_local_name("dyn:Specimen") == "Specimen"

    def test_unit_prefixed(self):
        assert NamespaceManager.extract_local_name("unit:MilliM") == "MilliM"

    def test_bare_name_unchanged(self):
        assert NamespaceManager.extract_local_name("A356") == "A356"

    def test_fragment_takes_precedence_over_path(self):
        """When both `#` and `/` are present, `#` wins (URI fragment semantics)."""
        assert NamespaceManager.extract_local_name(
            "http://example.org/path#frag"
        ) == "frag"

    def test_prefixed_with_colon_in_local_returns_last_segment(self):
        """`rsplit(':', 1)` returns the right-most segment."""
        assert NamespaceManager.extract_local_name("a:b:c") == "c"


# ============================================================================
# normalize_qudt_uri (static) — single-sourced QUDT prefix expansion shared
# by the OM-free base widgets (QuantityValueWidget, BoundsQuantityValueWidget,
# raw-data loader).
# ============================================================================

class TestNormalizeQudtUri:

    def test_unit_prefix_expands(self):
        assert NamespaceManager.normalize_qudt_uri("unit:MilliM") == (
            "http://qudt.org/vocab/unit/MilliM"
        )

    def test_qkdv_prefix_expands(self):
        assert NamespaceManager.normalize_qudt_uri("qkdv:Length") == (
            "http://qudt.org/vocab/quantitykind/Length"
        )

    def test_full_uri_passes_through(self):
        full = "http://qudt.org/vocab/unit/MegaPA"
        assert NamespaceManager.normalize_qudt_uri(full) == full

    def test_non_qudt_prefix_unchanged(self):
        """dyn: (and any non-unit/qkdv prefix) is not a QUDT prefix — pass through."""
        assert NamespaceManager.normalize_qudt_uri("dyn:Specimen") == "dyn:Specimen"

    def test_empty_returns_empty(self):
        assert NamespaceManager.normalize_qudt_uri("") == ""

    def test_strips_whitespace_and_quotes(self):
        assert NamespaceManager.normalize_qudt_uri('  "unit:SEC"  ') == (
            "http://qudt.org/vocab/unit/SEC"
        )

    def test_bare_name_unchanged(self):
        assert NamespaceManager.normalize_qudt_uri("MilliM") == "MilliM"

    def test_expansion_matches_instance_registry(self):
        """Static expansion must agree with the instance ``self.UNIT`` namespace."""
        nm = NamespaceManager()
        assert NamespaceManager.normalize_qudt_uri("unit:MilliM") == str(
            nm.UNIT["MilliM"]
        )
        assert NamespaceManager.normalize_qudt_uri("qkdv:Length") == str(
            nm.QKDV["Length"]
        )


# ============================================================================
# looks_like_uri (static)
# ============================================================================

class TestLooksLikeUri:

    def test_full_http_url(self):
        assert NamespaceManager.looks_like_uri("http://example.org/x") is True

    def test_full_https_url(self):
        assert NamespaceManager.looks_like_uri("https://example.org/x") is True

    def test_fragment_form(self):
        assert NamespaceManager.looks_like_uri(
            "https://dynamat.utep.edu/ontology#Specimen"
        ) is True

    def test_path_with_slash(self):
        assert NamespaceManager.looks_like_uri("foo/bar") is True

    def test_prefixed_short_form_is_false(self):
        """Critical: ``dyn:Specimen`` must NOT be reported as a URI shape —
        callers branch on this to decide between URIRef and resolve_prefixed_uri."""
        assert NamespaceManager.looks_like_uri("dyn:Specimen") is False

    def test_bare_name_is_false(self):
        assert NamespaceManager.looks_like_uri("A356") is False

    def test_empty_string_is_false(self):
        assert NamespaceManager.looks_like_uri("") is False

    def test_none_is_false(self):
        # Guarded by ``if not value`` — None matches and returns False
        assert NamespaceManager.looks_like_uri(None) is False


# ============================================================================
# uri_slug (static)
# ============================================================================

class TestUriSlug:

    def test_alphanumeric_passthrough(self):
        assert NamespaceManager.uri_slug("epoch_metrics") == "epoch_metrics"

    def test_dash_becomes_underscore(self):
        assert NamespaceManager.uri_slug("per-test_metrics") == "per_test_metrics"

    def test_dot_becomes_underscore(self):
        assert NamespaceManager.uri_slug("checkpoint.final") == "checkpoint_final"

    def test_runs_collapsed(self):
        """Multiple non-alphanumerics collapse to a single underscore."""
        assert NamespaceManager.uri_slug("foo---bar") == "foo_bar"

    def test_leading_trailing_underscores_trimmed(self):
        assert NamespaceManager.uri_slug("-foo-") == "foo"

    def test_empty_input_returns_fallback(self):
        assert NamespaceManager.uri_slug("") == "file"

    def test_all_punctuation_returns_fallback(self):
        """Input that slugifies to empty falls back to the ``"file"`` sentinel."""
        assert NamespaceManager.uri_slug("---") == "file"
        assert NamespaceManager.uri_slug("...") == "file"
        assert NamespaceManager.uri_slug("___") == "file"

    def test_numbers_preserved(self):
        assert NamespaceManager.uri_slug("3500s") == "3500s"
        assert NamespaceManager.uri_slug("load_curve_3500s") == "load_curve_3500s"
