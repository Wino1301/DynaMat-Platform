"""Integration test: consensus_runner_round_trip.

Closes the **write → aggregate → re-read** loop for the inverse-
variance-weighted consensus aggregator.  Spans
:mod:`dynamat.ontology.consensus.consensus_runner` +
:mod:`dynamat.ontology.consensus.aggregation` + the IVW math kernel
+ rdflib I/O against synthetic elastic-test TTLs.

Today the consensus runner has 55 unit tests that pin each branch
in isolation; this test exercises the actual on-disk workflow:
write N elastic test TTLs with measured ``dyn:hasMeasuredWaveSpeed``
QuantityValues, populate the material catalog with the target
individual, run :meth:`ConsensusRunner.run`, re-parse the catalog,
and verify the consensus QV BNode matches the closed-form IVW
formula against the synthetic measurements.

Workflow steps:
  1. Set up isolated tmp ELASTIC_DIR + the open / restricted
     individuals roots so the runner doesn't touch production
     user-data or overwrite real catalog files.
  2. Write a minimal user material_individuals.ttl carrying the target
     material individual (no measurements yet — the catalog starts
     clean).
  3. Write N synthetic elastic test TTLs.  Each test ::SHPBCompression
     instance references an incident bar that points at the target
     material; each carries a ``dyn:hasMeasuredWaveSpeed`` QV BNode
     with a known value + uncertainty.
  4. Pre-flight: ``count_tests`` returns N (the runner sees the
     test files + measurements).
  5. Run aggregation: ``ConsensusRunner.run(material_uri,
     'hasWaveSpeed')`` returns True.
  6. Re-parse the catalog TTL — assert a consensus QV BNode now
     hangs off the material via ``dyn:hasWaveSpeed``, carries
     ``dc:source "Consensus"``, and has ``prov:wasDerivedFrom``
     links to every contributing test.
  7. Verify the closed-form IVW math: numericValue == Σ(vᵢ/σᵢ²) /
     Σ(1/σᵢ²) and standardUncertainty == 1 / √Σ(1/σᵢ²).
  8. Below-threshold case: with only 2 tests (< MIN_CONSENSUS_TESTS
     default 3), ``run`` returns False and no Consensus BNode is
     written.
  9. Re-run idempotency: a second ``run`` with different measured
     values replaces the existing Consensus BNode (Literature
     preserved if any).

Fixtures used:
  - ``ontology_manager`` (session) — runner constructor argument;
    used internally for namespace + fallback bar→material lookup.
  - ``tmp_path`` (function) — isolates filesystem state per test.

Validates that:
- The runner discovers test files under ``config.ELASTIC_DIR``,
  resolves the bar→material→target chain via ``_test_matches``,
  and extracts every QV BNode tied to the target via
  ``_extract_from_file``.
- :func:`inverse_variance_weighted_mean` produces the documented
  closed-form result for known inputs (value + uncertainty +
  test count match analytical formulas).
- The ``_write_consensus`` step lands the result as a new
  ``dc:source "Consensus"`` BNode on the catalog TTL with the
  documented predicates (``qudt:numericValue`` /
  ``qudt:standardUncertainty`` / ``qudt:unit`` /
  ``qudt:hasQuantityKind`` + ``dc:source`` + ``prov:wasDerivedFrom``).
- The ``MIN_CONSENSUS_TESTS`` gate blocks under-N runs (False
  return, no write).
- Re-running replaces an existing Consensus BNode — pins
  idempotency for the documented "trigger threshold" path that
  re-runs the aggregation as new tests are added.

What this test proves end-to-end:
The catalog-aggregation pipeline — write a new elastic test →
runner discovers it → IVW aggregator pulls the measurement → new
consensus value lands on the catalog — works against real on-disk
TTL data.  Regressions in any of the spanned modules (runner
discovery, aggregator math, BNode-tree writer) surface here even
when the per-module unit tests still pass.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from dynamat import config as _cfg
from dynamat.ontology.consensus.consensus_runner import ConsensusRunner


DYN_NS = "https://dynamat.utep.edu/ontology#"
QUDT_NS = "http://qudt.org/schema/qudt/"
DC_SOURCE = URIRef("http://purl.org/dc/terms/source")
PROV_DERIVED_FROM = URIRef("http://www.w3.org/ns/prov#wasDerivedFrom")
QUDT_QV = URIRef(QUDT_NS + "QuantityValue")
QUDT_NUMERIC_VALUE = URIRef(QUDT_NS + "numericValue")
QUDT_STD_UNCERTAINTY = URIRef(QUDT_NS + "standardUncertainty")
QUDT_UNIT = URIRef(QUDT_NS + "unit")
QUDT_QK = URIRef(QUDT_NS + "hasQuantityKind")

# Target material + bar used across this test file.  Names picked so
# they cannot collide with any production catalog individual.
TARGET_MATERIAL_URI = f"{DYN_NS}TestMaterial_ConsensusIntegTest"
TEST_BAR_URI = f"{DYN_NS}TestBar_ConsensusIntegTest"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def isolated_dirs(monkeypatch, tmp_path) -> dict:
    """Redirect every directory the runner touches to tmp_path.

    The runner reads from ``config.ELASTIC_DIR`` and writes into the
    user-individuals file that holds the target
    (``config.USER_INDIVIDUALS_DIR`` / ``RESTRICTED_INDIVIDUALS_DIR``).
    Patch all of them so the test never touches production user data.
    """
    elastic_dir = tmp_path / "elastic_tests"
    elastic_dir.mkdir(parents=True, exist_ok=True)
    individuals_dir = tmp_path / "individuals"
    individuals_dir.mkdir(parents=True, exist_ok=True)
    restricted_dir = tmp_path / "restricted" / "individuals"
    restricted_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(_cfg.config, "ELASTIC_DIR", elastic_dir)
    monkeypatch.setattr(_cfg, "ELASTIC_DIR", elastic_dir, raising=False)
    monkeypatch.setattr(_cfg.config, "USER_INDIVIDUALS_DIR", individuals_dir)
    monkeypatch.setattr(_cfg.config, "RESTRICTED_INDIVIDUALS_DIR", restricted_dir)

    return {"elastic_dir": elastic_dir, "individuals_dir": individuals_dir}


@pytest.fixture
def catalog_path(isolated_dirs) -> Path:
    """Write a minimal material_individuals.ttl with the target material.

    The catalog starts CLEAN — no existing measurements on the target
    individual.  The runner's job is to put the first consensus
    BNode there.
    """
    path = isolated_dirs["individuals_dir"] / "material_individuals.ttl"
    path.write_text(
        f"""@prefix dyn: <{DYN_NS}> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

dyn:TestMaterial_ConsensusIntegTest a owl:NamedIndividual ;
    rdfs:label "Test material for consensus integration" .
""",
        encoding="utf-8",
    )
    return path


def _write_elastic_test(
    elastic_dir: Path,
    test_id: str,
    *,
    wave_speed: float,
    uncertainty: float,
) -> str:
    """Write a single synthetic elastic test TTL.

    Schema mirrors what the consensus runner expects: a
    ``dyn:SHPBCompression`` instance with a ``dyn:hasIncidentBar``
    link to a test bar whose ``dyn:hasMaterial`` points at the
    target material, plus a ``dyn:hasMeasuredWaveSpeed`` QV BNode
    carrying numericValue + standardUncertainty.

    Returns the test URI so callers can compare against
    ``prov:wasDerivedFrom`` later.
    """
    folder = elastic_dir / test_id
    folder.mkdir(parents=True, exist_ok=True)
    test_uri = f"{DYN_NS}{test_id}"
    bar_uri = TEST_BAR_URI

    (folder / f"{test_id}.ttl").write_text(
        f"""@prefix dyn: <{DYN_NS}> .
@prefix qudt: <{QUDT_NS}> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:{test_id} a owl:NamedIndividual, dyn:SHPBCompression ;
    dyn:hasIncidentBar <{bar_uri}> ;
    dyn:hasMeasuredWaveSpeed [
        a qudt:QuantityValue ;
        qudt:numericValue "{wave_speed}"^^xsd:double ;
        qudt:standardUncertainty "{uncertainty}"^^xsd:double ;
        qudt:unit unit:M-PER-SEC ;
        qudt:hasQuantityKind qkdv:Velocity
    ] .

<{bar_uri}> a owl:NamedIndividual ;
    dyn:hasMaterial <{TARGET_MATERIAL_URI}> .
""",
        encoding="utf-8",
    )
    return test_uri


# ============================================================================
# IVW closed-form reference
# ============================================================================

def _ivw_expected(measurements: list[tuple[float, float]]) -> tuple[float, float]:
    """Closed-form IVW formula for the synthetic dataset.

    Used to derive the analytical expected consensus value /
    uncertainty so the assertions don't depend on running the
    aggregator twice (which would tautologically pass).
    """
    weights = [1.0 / (u ** 2) for _, u in measurements]
    total_w = sum(weights)
    mean = sum(w * v for w, (v, _) in zip(weights, measurements)) / total_w
    unc = 1.0 / math.sqrt(total_w)
    return mean, unc


# ============================================================================
# Step 4-7: happy path — write N tests, aggregate, verify
# ============================================================================

class TestHappyPath:

    @pytest.fixture
    def measurements(self) -> list[tuple[float, float]]:
        """3 synthetic wave-speed measurements with distinct uncertainties.

        Distinct uncertainties so the IVW weighting differs from a
        plain arithmetic mean — a regression that drops the weighting
        step would fail here.
        """
        return [
            (4953.3, 5.0),   # tightest uncertainty — pulls hardest
            (4950.0, 20.0),
            (4960.0, 50.0),  # loosest — minimal pull
        ]

    @pytest.fixture
    def populated(self, isolated_dirs, catalog_path, measurements):
        """Write 3 elastic test TTLs + the clean catalog."""
        test_uris = []
        for i, (v, u) in enumerate(measurements):
            test_id = f"ELASTIC_TEST_{i+1:03d}"
            test_uris.append(
                _write_elastic_test(
                    isolated_dirs["elastic_dir"], test_id,
                    wave_speed=v, uncertainty=u,
                )
            )
        return {
            "test_uris": test_uris,
            "catalog_path": catalog_path,
            "measurements": measurements,
        }

    def test_step_4_count_tests_matches(self, ontology_manager, populated):
        """``count_tests`` discovers the 3 synthetic tests and counts
        each one's measured QV BNode."""
        runner = ConsensusRunner(ontology_manager)
        assert runner.count_tests(TARGET_MATERIAL_URI, "hasWaveSpeed") == 3

    def test_step_5_run_returns_true(self, ontology_manager, populated):
        runner = ConsensusRunner(ontology_manager)
        assert runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed") is True

    def test_step_6_consensus_bnode_written_with_documented_predicates(
        self, ontology_manager, populated,
    ):
        runner = ConsensusRunner(ontology_manager)
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed")

        g = Graph()
        g.parse(populated["catalog_path"], format="turtle")
        material = URIRef(TARGET_MATERIAL_URI)
        wave_speed_prop = URIRef(f"{DYN_NS}hasWaveSpeed")

        qv_bnodes = list(g.objects(material, wave_speed_prop))
        assert len(qv_bnodes) == 1, (
            f"Expected exactly 1 consensus BNode, found {len(qv_bnodes)}"
        )
        bnode = qv_bnodes[0]

        # Documented type + provenance predicates.
        assert (bnode, RDF.type, QUDT_QV) in g
        sources = list(g.objects(bnode, DC_SOURCE))
        assert any(str(s) == "Consensus" for s in sources), (
            f"Consensus BNode missing dc:source 'Consensus' "
            f"(got sources={[str(s) for s in sources]})"
        )
        # Every contributing test surfaces in prov:wasDerivedFrom.
        derived = {str(o) for o in g.objects(bnode, PROV_DERIVED_FROM)}
        expected_derived = set(populated["test_uris"])
        assert derived == expected_derived, (
            f"prov:wasDerivedFrom mismatch:\n  got={sorted(derived)}\n"
            f"  expected={sorted(expected_derived)}"
        )

    def test_step_7_ivw_math_matches_closed_form(
        self, ontology_manager, populated, measurements,
    ):
        """Compare the written consensus value + uncertainty to the
        closed-form IVW formula.

        Tolerance note: rdflib's default turtle serializer normalises
        ``xsd:double`` literals to scientific notation with **5
        significant digits** (e.g. ``4953.17016`` → ``4.95317e+03``).
        That precision limit is below typical wave-speed measurement
        uncertainty (5–50 m/s on a ~5000 m/s mean) so not a platform
        bug, but it bounds this test's match tolerance to ~1e-5
        relative.  The consensus runner calls ``g.serialize`` directly
        (not ``rdf_core.save_graph``), so production writes pick up
        the same precision limit.
        """
        runner = ConsensusRunner(ontology_manager)
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed")

        g = Graph()
        g.parse(populated["catalog_path"], format="turtle")
        material = URIRef(TARGET_MATERIAL_URI)
        wave_speed_prop = URIRef(f"{DYN_NS}hasWaveSpeed")
        bnode = next(g.objects(material, wave_speed_prop))

        actual_value = float(next(g.objects(bnode, QUDT_NUMERIC_VALUE)))
        actual_unc = float(next(g.objects(bnode, QUDT_STD_UNCERTAINTY)))

        expected_value, expected_unc = _ivw_expected(measurements)
        # rel=1e-5 matches rdflib's 5-significant-digit serialisation.
        assert actual_value == pytest.approx(expected_value, rel=1e-5), (
            f"Consensus value {actual_value} ≠ closed-form IVW "
            f"{expected_value}"
        )
        assert actual_unc == pytest.approx(expected_unc, rel=1e-5), (
            f"Consensus uncertainty {actual_unc} ≠ closed-form "
            f"{expected_unc}"
        )

    def test_step_7_unit_and_quantity_kind_emitted(
        self, ontology_manager, populated,
    ):
        """The runner stamps ``unit:M-PER-SEC`` + ``qkdv:Velocity``
        from ``_PROPERTY_CONFIG['hasWaveSpeed']`` regardless of what
        unit the test TTLs reported.  Pin both predicates."""
        runner = ConsensusRunner(ontology_manager)
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed")

        g = Graph()
        g.parse(populated["catalog_path"], format="turtle")
        material = URIRef(TARGET_MATERIAL_URI)
        wave_speed_prop = URIRef(f"{DYN_NS}hasWaveSpeed")
        bnode = next(g.objects(material, wave_speed_prop))

        units = list(g.objects(bnode, QUDT_UNIT))
        assert any("M-PER-SEC" in str(u) for u in units), (
            f"Consensus BNode missing unit:M-PER-SEC (got {units})"
        )
        kinds = list(g.objects(bnode, QUDT_QK))
        assert any("Velocity" in str(k) for k in kinds), (
            f"Consensus BNode missing qkdv:Velocity (got {kinds})"
        )


# ============================================================================
# Step 8: below-threshold case — MIN_CONSENSUS_TESTS gate
# ============================================================================

class TestBelowThreshold:
    """Fewer than ``config.MIN_CONSENSUS_TESTS`` valid measurements →
    ``run`` returns False and the catalog stays clean.  Pins the
    documented "don't publish an under-N consensus" contract."""

    def test_under_threshold_returns_false(
        self, ontology_manager, isolated_dirs, catalog_path,
    ):
        # MIN_CONSENSUS_TESTS defaults to 3; write only 2 tests.
        for i, (v, u) in enumerate([(4953.0, 5.0), (4950.0, 20.0)]):
            _write_elastic_test(
                isolated_dirs["elastic_dir"], f"ELASTIC_TEST_{i+1:03d}",
                wave_speed=v, uncertainty=u,
            )
        runner = ConsensusRunner(ontology_manager)
        assert runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed") is False

    def test_under_threshold_does_not_write_consensus(
        self, ontology_manager, isolated_dirs, catalog_path,
    ):
        for i, (v, u) in enumerate([(4953.0, 5.0), (4950.0, 20.0)]):
            _write_elastic_test(
                isolated_dirs["elastic_dir"], f"ELASTIC_TEST_{i+1:03d}",
                wave_speed=v, uncertainty=u,
            )
        runner = ConsensusRunner(ontology_manager)
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed")

        # Catalog still has no wave-speed measurements on the target.
        g = Graph()
        g.parse(catalog_path, format="turtle")
        material = URIRef(TARGET_MATERIAL_URI)
        wave_speed_prop = URIRef(f"{DYN_NS}hasWaveSpeed")
        assert list(g.objects(material, wave_speed_prop)) == []


# ============================================================================
# Step 9: re-run replaces existing Consensus BNode (idempotency)
# ============================================================================

class TestRerunIdempotent:
    """Re-running aggregation after new tests land must replace the
    existing Consensus BNode with the updated value — the documented
    "trigger threshold" workflow re-aggregates as new tests come in.
    """

    def test_rerun_replaces_consensus_bnode(
        self, ontology_manager, isolated_dirs, catalog_path,
    ):
        # First round: 3 tests with one set of measurements.
        for i, (v, u) in enumerate([
            (4953.0, 5.0), (4950.0, 20.0), (4960.0, 50.0),
        ]):
            _write_elastic_test(
                isolated_dirs["elastic_dir"], f"ELASTIC_TEST_{i+1:03d}",
                wave_speed=v, uncertainty=u,
            )
        runner = ConsensusRunner(ontology_manager)
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed")

        # Second round: append a 4th test with a very different value.
        # The new IVW result should differ from the first run.
        _write_elastic_test(
            isolated_dirs["elastic_dir"], "ELASTIC_TEST_004",
            wave_speed=5000.0, uncertainty=3.0,
        )
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed")

        # Still exactly ONE Consensus BNode (the old one was replaced).
        g = Graph()
        g.parse(catalog_path, format="turtle")
        material = URIRef(TARGET_MATERIAL_URI)
        wave_speed_prop = URIRef(f"{DYN_NS}hasWaveSpeed")
        bnodes = list(g.objects(material, wave_speed_prop))
        consensus_bnodes = [
            b for b in bnodes
            if any(str(s) == "Consensus" for s in g.objects(b, DC_SOURCE))
        ]
        assert len(consensus_bnodes) == 1, (
            f"Re-run produced {len(consensus_bnodes)} Consensus BNodes; "
            "old one was not purged"
        )

        # The new consensus reflects all 4 tests.
        new_bnode = consensus_bnodes[0]
        derived = list(g.objects(new_bnode, PROV_DERIVED_FROM))
        assert len(derived) == 4


# ============================================================================
# Unknown property — defensive guard
# ============================================================================

def test_unknown_property_returns_false(
    ontology_manager, isolated_dirs, catalog_path,
):
    """``run`` against an unknown consensus property must return
    False without raising (documented ``_PROPERTY_CONFIG.get(...)``
    miss path)."""
    runner = ConsensusRunner(ontology_manager)
    assert runner.run(TARGET_MATERIAL_URI, "hasSomeUnknownProperty") is False
