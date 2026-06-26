"""Integration test: kg_bridge_consistency.

Asserts the federated knowledge graph stays internally consistent
across the bridge ↔ ontology seam, focused on the two failure modes
that matter:

1. **Canonical-term resolution**: a curated whitelist of platform
   terms (``dyn:Specimen``, ``dyn:hasOriginalLength``, ``dyn:PINN``,
   etc.) MUST appear in ``ontology_graph.json``.  When one of these
   is renamed or removed, the test fails — catches ontology rename
   drift at the source.

2. **Stale-rename stoplist**: no production code may reference URIs
   that were explicitly renamed (e.g. ``dyn:PINN`` after the
   2026-05-20 rename to ``dyn:PINN``).  Catches incomplete renames
   that left stale docstring or code references behind.

Plus the structural invariants from the 2026-05-20 ``tests/`` coverage
extension:

3. Both ``code_origin == "production"`` and ``code_origin == "test"``
   edges exist in ``bridge_edges.json`` — confirms the bridge walk
   covers both trees.

4. Every bridge edge carries a ``code_origin`` tag — the documented
   post-extension contract.

Spans the federated KG (``tools/kg/extractors/*``) + the ontology
(``ontology/manager``) + every Python file under ``src/dynamat/``
the bridge captured.

Skipped (deferred to follow-up): broad "every prefixed URI must
resolve" check.  The bridge captures references to terms declared
as ``rdf:Property`` in the constraint vocabulary
(``gui_constraint_vocabulary.ttl``) and several ``dyn:has*``
annotation properties, but the ontology extractor's SPARQL queries
filter on ``owl:DatatypeProperty`` / ``owl:ObjectProperty`` and
miss them.  Until the extractor picks up ``rdf:Property``
declarations, a broad orphan check produces ~50 false positives.

Workflow steps:
  1. Load ``bridge_edges.json`` + ``ontology_graph.json`` (skip on
     missing — point to ``/kg-rebuild all``).
  2. Assert every URI in ``CANONICAL_TERMS`` resolves to an
     ontology node.
  3. Assert no production bridge edge targets any URI in
     ``STALE_RENAME_STOPLIST``.
  4. Assert ``bridge_edges.json`` carries both production and test
     edges.
  5. Assert every edge has a ``code_origin`` tag.

Fixtures used (module-scoped JSON loaders):
  - ``bridge_edges`` — parsed ``bridge_edges.json``
  - ``ontology_node_ids`` — set of every node id (URI) in ontology_graph
  - ``kg_manifest`` — for git_sha staleness reporting in failures

Validates that:
- The canonical platform vocabulary survives ontology evolution —
  a rename of ``dyn:Specimen`` or ``dyn:hasOriginalLength`` would
  break the read/write loop and this test catches it.
- Explicit renames (tracked via ``STALE_RENAME_STOPLIST``) get
  removed from production code completely; new entries can be
  added when future renames happen.
- The bridge walk continues to cover both ``src/dynamat/`` and
  ``tests/`` — single-tree degradation surfaces here.

What this test proves end-to-end:
The knowledge graph remains internally consistent for the canonical
vocabulary the platform reads + writes daily, and renames propagate
cleanly through the codebase.  A regression in any of these — the
ontology layer dropping a core term, a code path missing a rename,
or the bridge walk losing a scan root — surfaces here on the next
``/kg-rebuild all`` + test run.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KG_OUT = PROJECT_ROOT / "tools" / "kg" / "out"

DYN_NS = "https://dynamat.utep.edu/ontology#"
GUI_NS = "https://dynamat.utep.edu/ontology/gui#"

# Canonical platform terms — the vocabulary that defines the platform's
# read/write loop.  These MUST resolve to ontology nodes; if any one
# is removed or renamed, the test fails and points the developer at
# the broken term.  Keep this list curated rather than auto-generated —
# the point is regression on terms we explicitly care about.
CANONICAL_TERMS = frozenset([
    # Core classes
    DYN_NS + "Specimen",
    DYN_NS + "SpecimenBatchID",
    DYN_NS + "Material",
    DYN_NS + "CalibrationConfig",
    DYN_NS + "CalibrationMethod",
    DYN_NS + "Equipment",
    DYN_NS + "Bar",
    # Core measurement properties
    DYN_NS + "hasOriginalLength",
    DYN_NS + "hasOriginalDiameter",
    DYN_NS + "hasMaterial",
    DYN_NS + "hasSpecimenID",
    DYN_NS + "hasManufacturingMethod",
    # JC-PINN — verifies the 2026-05-20 rename landed in the ontology
    DYN_NS + "PINN",
    DYN_NS + "PINNHyperparameterConfig",
    DYN_NS + "SimplifiedFit",
    DYN_NS + "SimplifiedFitHyperparameterConfig",
])

# Stale-rename stoplist — these URIs were explicitly renamed and must
# not appear in production code references anymore.  Each entry is
# annotated with the rename commit so future readers can trace the
# decision.  Adding a new rename: add the OLD URI here.
STALE_RENAME_STOPLIST = frozenset([
    # ``dyn:JCPINN`` → ``dyn:PINN`` on 2026-06-25 (Phase 4a, commit
    # `a16b2e03`).  The method individual was renamed off "JC" to
    # deconflate the model-agnostic PINN method (trains JC or ZA) from
    # the Johnson-Cook model; ``dyn:PINN`` is now the canonical name
    # (see CANONICAL_TERMS above) and ``dyn:JCPINN`` must not reappear.
    DYN_NS + "JCPINN",
])


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def bridge_edges():
    """Load bridge_edges.json or skip the module when the KG hasn't been built."""
    path = KG_OUT / "bridge_edges.json"
    if not path.exists():
        pytest.skip(
            f"{path.relative_to(PROJECT_ROOT)} missing — "
            "run `/kg-rebuild all` (or `python tools/kg/graph/build.py all`) "
            "to generate it before running KG consistency tests"
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def ontology_node_ids():
    """Load ontology_graph.json and return the set of every node id (URI)."""
    path = KG_OUT / "ontology_graph.json"
    if not path.exists():
        pytest.skip(
            f"{path.relative_to(PROJECT_ROOT)} missing — "
            "run `/kg-rebuild all` first"
        )
    with open(path, "r", encoding="utf-8") as f:
        graph = json.load(f)
    return {node["id"] for node in graph["nodes"]}


@pytest.fixture(scope="module")
def kg_manifest():
    """Load the KG manifest to surface freshness info in failure messages."""
    path = KG_OUT / "manifest.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================================
# KG artefact sanity
# ============================================================================

class TestKgArtefacts:
    """Sanity-check the KG artefacts before consistency checks."""

    def test_bridge_edges_has_edges(self, bridge_edges):
        assert isinstance(bridge_edges.get("edges"), list)
        assert len(bridge_edges["edges"]) > 0, (
            "bridge_edges.json is empty — rebuild may have failed silently"
        )

    def test_ontology_graph_has_nodes(self, ontology_node_ids):
        assert len(ontology_node_ids) > 0, (
            "ontology_graph.json is empty — rebuild may have failed silently"
        )

    def test_manifest_git_sha_present(self, kg_manifest):
        # Manifest carries the git_sha the KG was built against —
        # failure messages cite it so the reader knows whether the
        # KG is stale before chasing apparent orphans.
        if kg_manifest:
            assert "git_sha" in kg_manifest


# ============================================================================
# Canonical terms resolve
# ============================================================================

class TestCanonicalTermsResolve:
    """The curated platform vocabulary must always exist in the ontology
    graph.  Catches accidental removal or rename of core terms.
    """

    def test_every_canonical_term_in_ontology_graph(
        self, ontology_node_ids, kg_manifest,
    ):
        missing = sorted(
            uri for uri in CANONICAL_TERMS if uri not in ontology_node_ids
        )
        if missing:
            git_sha = kg_manifest.get("git_sha", "(no manifest)")
            lines = [
                f"{len(missing)} canonical platform term(s) missing from ontology_graph.json.",
                f"KG git_sha: {git_sha}.  Re-run /kg-rebuild all if the ontology has changed.",
                "If a term was intentionally removed, update CANONICAL_TERMS in this file.",
                "",
            ]
            for uri in missing:
                lines.append(f"  {uri}")
            raise AssertionError("\n".join(lines))


# ============================================================================
# Stale-rename stoplist
# ============================================================================

class TestNoStaleRenameReferences:
    """No production code may reference a URI that was explicitly
    renamed.  Each stoplist entry has a documented rename commit; the
    test names the offending sources so the developer knows where to
    update.
    """

    def test_no_production_references_to_stale_renames(
        self, bridge_edges, kg_manifest,
    ):
        violations: dict[str, list[str]] = {}
        for edge in bridge_edges["edges"]:
            target = edge.get("target", "")
            if target not in STALE_RENAME_STOPLIST:
                continue
            if edge.get("code_origin") != "production":
                # Tests may reference the old URI for regression
                # purposes (e.g. asserting the rename happened).
                # Only production code needs to be clean.
                continue
            src = edge.get("source", "?")
            violations.setdefault(target, []).append(src)

        if violations:
            git_sha = kg_manifest.get("git_sha", "(no manifest)")
            lines = [
                f"{sum(len(v) for v in violations.values())} production reference(s) "
                f"to {len(violations)} stale-renamed URI(s).",
                f"KG git_sha: {git_sha}.",
                "",
            ]
            for uri, sources in sorted(violations.items()):
                lines.append(f"  {uri}  ({len(sources)} reference(s))")
                for src in sources[:5]:
                    lines.append(f"    at {src}")
                if len(sources) > 5:
                    lines.append(f"    ... and {len(sources) - 5} more")
            raise AssertionError("\n".join(lines))


# ============================================================================
# Origin-coverage structural invariants
# ============================================================================

class TestOriginCoverage:
    """Pin that the bridge captures references from BOTH production
    code and tests.  If either count drops to zero, the
    ``tools/kg/extractors/uri_bridge.py`` walk lost a scan root —
    the test would otherwise silently degrade to single-tree
    coverage.
    """

    def test_production_references_captured(self, bridge_edges):
        prod = [
            e for e in bridge_edges["edges"]
            if e.get("code_origin") == "production"
        ]
        assert len(prod) > 0, (
            "bridge has zero production-tagged edges — "
            "src/dynamat/ scan root may be missing"
        )

    def test_test_references_captured(self, bridge_edges):
        tests = [
            e for e in bridge_edges["edges"]
            if e.get("code_origin") == "test"
        ]
        assert len(tests) > 0, (
            "bridge has zero test-tagged edges — "
            "tests/ scan root may be missing (added 2026-05-20 in commit ed49be0)"
        )

    def test_no_untagged_edges(self, bridge_edges):
        # Documented post-2026-05-20 contract: every edge carries
        # code_origin.  An untagged edge means the tagging loop in
        # extract_bridge skipped a file.
        untagged = [
            e for e in bridge_edges["edges"]
            if "code_origin" not in e
        ]
        assert untagged == [], (
            f"{len(untagged)} bridge edge(s) missing code_origin tag"
        )
