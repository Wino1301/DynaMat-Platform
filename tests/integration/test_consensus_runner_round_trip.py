"""Integration test: consensus_runner_round_trip.

Closes the **write -> aggregate -> re-read** loop of the consensus.
Spans :mod:`dynamat.ontology.consensus.consensus_runner`,
:mod:`dynamat.ontology.consensus.measured_tests`,
:mod:`dynamat.ontology.consensus.aggregation` and the rdflib I/O against
synthetic elastic-test TTLs, on disk and in the layout the record writer
saves.

Workflow steps:
  1. Isolated ELASTIC_DIR, specimen and individuals roots, so nothing
     touches the user's data.
  2. A catalog TTL with the target material and no measurement.
  3. N synthetic elastic tests, each stating its transmission bar's
     ``dyn:hasEchoSpeed`` (``prov:wasGeneratedBy`` the test); the bar
     points at the material.
  4. ``count_tests`` returns N.
  5. ``run(material, 'hasWaveSpeed')`` returns True.
  6. The re-parsed catalog holds one ``dc:source "Consensus"`` value,
     typed ``dyn:DeterminedValue``, from a ``dyn:ConsensusActivity``
     ``prov:wasInformedBy`` every test.
  7. Its value is the tests' median and its uncertainty the scaled
     median absolute deviation (1.4826 MAD), computed here by hand.
  8. Below ``MIN_CONSENSUS_TESTS``: ``run`` returns False and writes
     nothing.
  9. A re-run with a fourth test replaces the value: one Consensus node,
     four tests behind it, and the outlier it adds barely moves it.

Per-branch behaviour is pinned in
``tests/ontology/consensus/test_consensus_runner.py``; this file fails
when the modules stop agreeing with each other.
"""

from __future__ import annotations

import statistics
from pathlib import Path

import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from dynamat import config as _cfg
from dynamat.ontology.consensus.consensus_runner import ConsensusRunner


DYN_NS = "https://dynamat.utep.edu/ontology#"
QUDT_NS = "http://qudt.org/schema/qudt/"
DC_SOURCE = URIRef("http://purl.org/dc/terms/source")
PROV_GENERATED_BY = URIRef("http://www.w3.org/ns/prov#wasGeneratedBy")
PROV_INFORMED_BY = URIRef("http://www.w3.org/ns/prov#wasInformedBy")
QUDT_QV = URIRef(QUDT_NS + "QuantityValue")
QUDT_NUMERIC_VALUE = URIRef(QUDT_NS + "numericValue")
QUDT_STD_UNCERTAINTY = URIRef(QUDT_NS + "standardUncertainty")
QUDT_UNIT = URIRef(QUDT_NS + "unit")
QUDT_QK = URIRef(QUDT_NS + "hasQuantityKind")

# Target material + bar used across this test file.  Names picked so
# they cannot collide with any production catalog individual.
TARGET_MATERIAL_URI = f"{DYN_NS}TestMaterial_ConsensusIntegTest"
TEST_BAR_URI = f"{DYN_NS}TestBar_ConsensusIntegTest"
USER = f"{DYN_NS}User_Tester"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def isolated_dirs(monkeypatch, tmp_path) -> dict:
    """Redirect every directory the runner touches to tmp_path.

    The runner reads from ``config.ELASTIC_DIR`` and the specimen roots and writes into the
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
    # The consensus scans the open specimen root too (specimen tests state an echo speed).
    specimens_dir = tmp_path / "specimens"
    specimens_dir.mkdir()
    monkeypatch.setattr(_cfg.config, "SPECIMENS_DIR", specimens_dir)
    monkeypatch.setattr(_cfg.config, "RESTRICTED_SPECIMENS_DIR", tmp_path / "restricted" / "specimens")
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

    As the record writer lays it out: the test names its transmission
    bar, and states ``dyn:hasEchoSpeed`` on it, generated by the test.
    The bar's ``dyn:hasMaterial`` (a catalog fact) is in the file too,
    since the test bar is in no catalog.

    Returns the test URI so callers can compare against the consensus
    run's ``prov:wasInformedBy`` later.
    """
    folder = elastic_dir / test_id
    folder.mkdir(parents=True, exist_ok=True)
    test_uri = f"{DYN_NS}{test_id}"
    bar_uri = TEST_BAR_URI

    (folder / f"{test_id}.ttl").write_text(
        f"""@prefix dc: <http://purl.org/dc/terms/> .
@prefix dyn: <{DYN_NS}> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix qudt: <{QUDT_NS}> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:{test_id} a owl:NamedIndividual, dyn:SHPBCompression ;
    dyn:hasTransmissionBar <{bar_uri}> .

<{bar_uri}> dyn:hasEchoSpeed [
        a qudt:QuantityValue, dyn:DeterminedValue ;
        dc:source "Computed"^^xsd:string ;
        qudt:numericValue "{wave_speed}"^^xsd:double ;
        qudt:standardUncertainty "{uncertainty}"^^xsd:double ;
        qudt:unit unit:M-PER-SEC ;
        qudt:hasQuantityKind qkdv:Velocity ;
        prov:wasGeneratedBy dyn:{test_id}
    ] ;
    dyn:hasMaterial <{TARGET_MATERIAL_URI}> .
""",
        encoding="utf-8",
    )
    return test_uri


# ============================================================================
# Closed-form reference
# ============================================================================

def _expected_consensus(measurements: list[tuple[float, float]]) -> tuple[float, float]:
    """Median and scaled median absolute deviation, computed without the aggregator."""
    values = [v for v, _ in measurements]
    median = statistics.median(values)
    return median, 1.4826 * statistics.median(abs(v - median) for v in values)


# ============================================================================
# Step 4-7: happy path — write N tests, aggregate, verify
# ============================================================================

class TestHappyPath:

    @pytest.fixture
    def measurements(self) -> list[tuple[float, float]]:
        """3 synthetic echo speeds whose median is neither their mean nor the most certain one."""
        return [
            (4953.3, 5.0),
            (4950.0, 1.0),   # the tightest: an inverse-variance weighting would land on it
            (4970.0, 50.0),  # an outlier: it would pull the plain mean to 4957.8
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
        assert runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed", user=USER) is True

    def test_step_6_consensus_bnode_written_with_documented_predicates(
        self, ontology_manager, populated,
    ):
        runner = ConsensusRunner(ontology_manager)
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed", user=USER)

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
        assert (bnode, RDF.type, URIRef(f"{DYN_NS}DeterminedValue")) in g
        sources = list(g.objects(bnode, DC_SOURCE))
        assert any(str(s) == "Consensus" for s in sources), (
            f"Consensus BNode missing dc:source 'Consensus' "
            f"(got sources={[str(s) for s in sources]})"
        )
        # Every contributing test informed the run that computed the value.
        run = g.value(bnode, PROV_GENERATED_BY)
        assert (run, RDF.type, URIRef(f"{DYN_NS}ConsensusActivity")) in g
        assert {str(o) for o in g.objects(run, PROV_INFORMED_BY)} == set(populated["test_uris"])

    def test_step_7_value_and_spread_match_closed_form(
        self, ontology_manager, populated, measurements,
    ):
        """The catalog holds the tests' median and their scaled MAD.

        At full precision: the runner writes its block into the file's
        text itself, so rdflib's serializer does not round the doubles.
        """
        runner = ConsensusRunner(ontology_manager)
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed", user=USER)

        g = Graph()
        g.parse(populated["catalog_path"], format="turtle")
        material = URIRef(TARGET_MATERIAL_URI)
        wave_speed_prop = URIRef(f"{DYN_NS}hasWaveSpeed")
        bnode = next(g.objects(material, wave_speed_prop))

        actual_value = float(next(g.objects(bnode, QUDT_NUMERIC_VALUE)))
        actual_unc = float(next(g.objects(bnode, QUDT_STD_UNCERTAINTY)))

        expected_value, expected_unc = _expected_consensus(measurements)
        assert actual_value == pytest.approx(expected_value, rel=1e-12), (
            f"Consensus value {actual_value} ≠ median "
            f"{expected_value}"
        )
        assert actual_unc == pytest.approx(expected_unc, rel=1e-4), (
            f"Consensus uncertainty {actual_unc} ≠ scaled MAD "
            f"{expected_unc}"
        )

    def test_step_7_unit_and_quantity_kind_emitted(
        self, ontology_manager, populated,
    ):
        """The runner stamps ``unit:M-PER-SEC`` + ``qkdv:Velocity``
        from ``_PROPERTY_CONFIG['hasWaveSpeed']`` regardless of what
        unit the test TTLs reported.  Pin both predicates."""
        runner = ConsensusRunner(ontology_manager)
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed", user=USER)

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
        assert runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed", user=USER) is False

    def test_under_threshold_does_not_write_consensus(
        self, ontology_manager, isolated_dirs, catalog_path,
    ):
        for i, (v, u) in enumerate([(4953.0, 5.0), (4950.0, 20.0)]):
            _write_elastic_test(
                isolated_dirs["elastic_dir"], f"ELASTIC_TEST_{i+1:03d}",
                wave_speed=v, uncertainty=u,
            )
        runner = ConsensusRunner(ontology_manager)
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed", user=USER)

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
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed", user=USER)

        # Second round: append a 4th test with a very different value.
        # The median moves between the two middle values, not to the outlier.
        _write_elastic_test(
            isolated_dirs["elastic_dir"], "ELASTIC_TEST_004",
            wave_speed=5000.0, uncertainty=3.0,
        )
        runner.run(TARGET_MATERIAL_URI, "hasWaveSpeed", user=USER)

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
        assert len(list(g.objects(g.value(new_bnode, PROV_GENERATED_BY), PROV_INFORMED_BY))) == 4
        # 4950, 4953, 4960, 5000
        assert float(g.value(new_bnode, QUDT_NUMERIC_VALUE)) == pytest.approx(4956.5)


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
    assert runner.run(TARGET_MATERIAL_URI, "hasSomeUnknownProperty", user=USER) is False
