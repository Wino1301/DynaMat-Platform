"""Unit tests for dynamat.ontology.consensus.consensus_runner.

Workflow layer that wraps the inverse-variance aggregator with TTL I/O.
Tests redirect ``config.{ELASTIC_DIR,SPECIMENS_DIR,ONTOLOGY_DIR}`` to a
``tmp_path``-based tree, build small test + catalog TTL files in the
expected layout, and assert the runner discovers / aggregates / writes
back correctly. The ``OntologyManager`` dependency is satisfied by a
lightweight stub exposing only ``.graph`` (the bar → material fallback
lookup is all the runner needs from it).

Validates that:
- ``count_tests`` returns the number of matching tests without writing.
- ``run`` is False for unknown property names and when fewer than
  ``MIN_CONSENSUS_TESTS`` measurements are found.
- ``run`` writes a consensus ``qudt:QuantityValue`` BNode with the
  correct numeric, uncertainty, unit, quantity-kind, ``dc:source
  "Consensus"``, and one ``prov:wasDerivedFrom`` per contributing test.
- An existing ``dc:source "Consensus"`` BNode is replaced; a
  ``dc:source "Literature"`` BNode on the same property is preserved.
- Wave-speed matching follows ``test -> hasIncidentBar -> hasMaterial``
  and consults the ontology graph when the test file omits the
  ``hasMaterial`` triple.
- Rise-time matching follows the direct ``test -> hasPulseShaper`` link.
- Wave-speed scans only ``ELASTIC_DIR``; rise-time scans both
  ``ELASTIC_DIR`` and ``SPECIMENS_DIR``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.config import config
from dynamat.ontology.consensus.consensus_runner import ConsensusRunner


# ============================================================================
# Namespaces (mirror the runner; kept local so the tests stay self-contained)
# ============================================================================

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
PROV = Namespace("http://www.w3.org/ns/prov#")
DC = Namespace("http://purl.org/dc/terms/")


# ============================================================================
# Stub OntologyManager — runner reads .graph and (since the export-control
# routing of the target file) .namespace_manager for URI resolution.
# ============================================================================

class StubOM:
    def __init__(self, graph: Optional[Graph] = None):
        from dynamat.ontology import NamespaceManager

        self.graph = graph if graph is not None else Graph()
        self.namespace_manager = NamespaceManager(self.graph)


# ============================================================================
# TTL-builder helpers
# ============================================================================

def _add_qv_bnode(
    g: Graph,
    subject: URIRef,
    predicate: URIRef,
    value: float,
    uncertainty: Optional[float],
    unit_uri: URIRef,
    qkdv_uri: URIRef,
    source: Optional[str] = None,
) -> BNode:
    bnode = BNode()
    g.add((subject, predicate, bnode))
    g.add((bnode, RDF.type, QUDT.QuantityValue))
    g.add((bnode, QUDT.numericValue, Literal(value, datatype=XSD.double)))
    g.add((bnode, QUDT.unit, unit_uri))
    g.add((bnode, QUDT.hasQuantityKind, qkdv_uri))
    if uncertainty is not None:
        g.add((bnode, QUDT.standardUncertainty,
               Literal(uncertainty, datatype=XSD.double)))
    if source is not None:
        g.add((bnode, DC.source, Literal(source)))
    return bnode


def write_wave_speed_test(
    path: Path,
    test_uri: URIRef,
    bar_uri: URIRef,
    wave_speed: float,
    wave_speed_unc: float,
    include_material_link: bool = False,
    material_uri: Optional[URIRef] = None,
) -> None:
    """Write a minimal SHPBCompression test TTL with hasMeasuredWaveSpeed."""
    g = Graph()
    g.add((test_uri, RDF.type, DYN.SHPBCompression))
    g.add((test_uri, DYN.hasIncidentBar, bar_uri))
    if include_material_link and material_uri is not None:
        g.add((bar_uri, DYN.hasMaterial, material_uri))
    _add_qv_bnode(
        g, test_uri, DYN.hasMeasuredWaveSpeed,
        wave_speed, wave_speed_unc, UNIT["M-PER-SEC"], QKDV.Velocity,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(path, format="turtle")


def write_rise_time_test(
    path: Path,
    test_uri: URIRef,
    shaper_uri: URIRef,
    rise_time: float,
    rise_time_unc: float,
) -> None:
    """Write a minimal SHPBCompression test TTL with hasPulseRiseTime."""
    g = Graph()
    g.add((test_uri, RDF.type, DYN.SHPBCompression))
    g.add((test_uri, DYN.hasPulseShaper, shaper_uri))
    _add_qv_bnode(
        g, test_uri, DYN.hasPulseRiseTime,
        rise_time, rise_time_unc, UNIT.MicroSEC, QKDV.Time,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(path, format="turtle")


def write_catalog(path: Path, individual_uri: URIRef,
                  type_uri: URIRef = DYN.Material) -> None:
    """Write a minimal catalog TTL declaring the target individual."""
    g = Graph()
    g.add((individual_uri, RDF.type, type_uri))
    path.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(path, format="turtle")


def read_graph(path: Path) -> Graph:
    g = Graph()
    g.parse(path, format="turtle")
    return g


# ============================================================================
# Environment fixture
# ============================================================================

@pytest.fixture
def env(tmp_path, monkeypatch):
    """Redirect config dirs to a tmp tree and lower MIN_CONSENSUS_TESTS to 3.

    Returns a dict with ``elastic``, ``specimens``, ``ontology``, ``catalog_dir``,
    ``material_ttl``, ``shaper_ttl`` paths and a ready-to-use StubOM."""
    elastic = tmp_path / "elastic"
    specimens = tmp_path / "specimens"
    ontology = tmp_path / "ontology"
    catalog_dir = ontology / "class_individuals"
    user_individuals = tmp_path / "individuals"
    restricted_specimens = tmp_path / "restricted" / "specimens"
    restricted_individuals = tmp_path / "restricted" / "individuals"
    elastic.mkdir()
    specimens.mkdir()
    catalog_dir.mkdir(parents=True)
    user_individuals.mkdir()
    restricted_specimens.mkdir(parents=True)
    restricted_individuals.mkdir(parents=True)

    monkeypatch.setattr(config, "ELASTIC_DIR", elastic)
    monkeypatch.setattr(config, "SPECIMENS_DIR", specimens)
    monkeypatch.setattr(config, "ONTOLOGY_DIR", ontology)
    monkeypatch.setattr(config, "MIN_CONSENSUS_TESTS", 3)
    # The runner unions both specimen roots and routes the target file
    # through the user / restricted individuals dirs — keep all of them
    # inside the tmp tree so tests never touch real user data.
    monkeypatch.setattr(config, "USER_INDIVIDUALS_DIR", user_individuals)
    monkeypatch.setattr(config, "RESTRICTED_SPECIMENS_DIR", restricted_specimens)
    monkeypatch.setattr(config, "RESTRICTED_INDIVIDUALS_DIR", restricted_individuals)

    return {
        "elastic": elastic,
        "specimens": specimens,
        "ontology": ontology,
        "catalog_dir": catalog_dir,
        "material_ttl": catalog_dir / "material_individuals.ttl",
        "shaper_ttl": catalog_dir / "mechanical_testing_individuals.ttl",
        "om": StubOM(),
    }


# Common URIs reused across tests
MATERIAL = URIRef(DYN["Al6061_T6"])
BAR = URIRef(DYN["Bar_C350"])
SHAPER = URIRef(DYN["Shaper_PaperShim"])
OTHER_MATERIAL = URIRef(DYN["SS316"])
OTHER_BAR = URIRef(DYN["Bar_Other"])
OTHER_SHAPER = URIRef(DYN["Shaper_Other"])


def _make_three_wavespeed_tests(env, values, uncs):
    """Helper: write 3 elastic test files where each bar points to MATERIAL."""
    for i, (v, u) in enumerate(zip(values, uncs)):
        folder = env["elastic"] / f"E{i}"
        folder.mkdir()
        write_wave_speed_test(
            folder / "test.ttl",
            test_uri=URIRef(DYN[f"Test{i}"]),
            bar_uri=BAR,
            wave_speed=v, wave_speed_unc=u,
            include_material_link=True, material_uri=MATERIAL,
        )


def _make_three_risetime_tests(env, values, uncs):
    for i, (v, u) in enumerate(zip(values, uncs)):
        folder = env["elastic"] / f"R{i}"
        folder.mkdir()
        write_rise_time_test(
            folder / "test.ttl",
            test_uri=URIRef(DYN[f"RiseTest{i}"]),
            shaper_uri=SHAPER,
            rise_time=v, rise_time_unc=u,
        )


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_stores_ontology_manager(self):
        om = StubOM()
        runner = ConsensusRunner(om)
        assert runner.om is om


# ============================================================================
# count_tests
# ============================================================================

class TestCountTests:

    def test_zero_when_no_tests(self, env):
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 0

    def test_counts_matching_wavespeed_tests(self, env):
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0],
                                    [10.0, 10.0, 10.0])
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 3

    def test_counts_matching_risetime_tests(self, env):
        _make_three_risetime_tests(env, [15.0, 16.0, 14.0],
                                   [0.5, 0.5, 0.5])
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(SHAPER), "hasRiseTime") == 3

    def test_unknown_property_returns_zero(self, env):
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(MATERIAL), "hasNonsenseProperty") == 0

    def test_only_matching_tests_counted(self, env):
        """Mix tests for MATERIAL and OTHER_MATERIAL — only matching counted."""
        # 2 for target material
        for i in range(2):
            folder = env["elastic"] / f"target{i}"
            folder.mkdir()
            write_wave_speed_test(
                folder / "t.ttl", URIRef(DYN[f"T{i}"]), BAR, 4950.0, 10.0,
                include_material_link=True, material_uri=MATERIAL,
            )
        # 3 for a different material
        for i in range(3):
            folder = env["elastic"] / f"other{i}"
            folder.mkdir()
            write_wave_speed_test(
                folder / "t.ttl", URIRef(DYN[f"O{i}"]), OTHER_BAR, 5000.0, 10.0,
                include_material_link=True, material_uri=OTHER_MATERIAL,
            )
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 2


# ============================================================================
# Scan directories — wave speed = elastic only; rise time = elastic + specimens
# ============================================================================

class TestScanDirectories:

    def test_wavespeed_ignores_specimens_dir(self, env):
        """A wave-speed test under SPECIMENS_DIR must NOT be counted —
        wave speed is an elastic-test-only measurement."""
        folder = env["specimens"] / "S0"
        folder.mkdir()
        write_wave_speed_test(
            folder / "t.ttl", URIRef(DYN["S0"]), BAR, 4950.0, 10.0,
            include_material_link=True, material_uri=MATERIAL,
        )
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 0

    def test_risetime_scans_both_dirs(self, env):
        """Rise-time tests can come from either elastic or specimens dir."""
        # 1 in elastic, 2 in specimens
        f_e = env["elastic"] / "E0"; f_e.mkdir()
        write_rise_time_test(f_e / "t.ttl", URIRef(DYN["E0"]), SHAPER, 15.0, 0.5)
        for i in range(2):
            f_s = env["specimens"] / f"S{i}"; f_s.mkdir()
            write_rise_time_test(f_s / "t.ttl", URIRef(DYN[f"S{i}"]),
                                 SHAPER, 16.0, 0.5)
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(SHAPER), "hasRiseTime") == 3


# ============================================================================
# run — early-exit paths
# ============================================================================

class TestRunEarlyExit:

    def test_unknown_property_returns_false(self, env):
        runner = ConsensusRunner(env["om"])
        assert runner.run(str(MATERIAL), "hasNonsenseProperty") is False

    def test_below_min_tests_returns_false(self, env):
        """Two tests with min=3 → no consensus written."""
        _make_three_wavespeed_tests(env, [4950.0, 4960.0], [10.0, 10.0])
        runner = ConsensusRunner(env["om"])
        # Catalog must exist for the would-be write path; but we never get there
        write_catalog(env["material_ttl"], MATERIAL)
        assert runner.run(str(MATERIAL), "hasWaveSpeed") is False

    def test_below_min_tests_does_not_modify_catalog(self, env):
        write_catalog(env["material_ttl"], MATERIAL)
        before = read_graph(env["material_ttl"])
        _make_three_wavespeed_tests(env, [4950.0, 4960.0], [10.0, 10.0])
        runner = ConsensusRunner(env["om"])
        runner.run(str(MATERIAL), "hasWaveSpeed")
        after = read_graph(env["material_ttl"])
        # Identical content — no triples added or removed
        assert set(before) == set(after)


# ============================================================================
# run — wave-speed happy path
# ============================================================================

class TestRunWaveSpeed:

    def test_returns_true_on_success(self, env):
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0],
                                    [10.0, 10.0, 10.0])
        write_catalog(env["material_ttl"], MATERIAL)
        runner = ConsensusRunner(env["om"])
        assert runner.run(str(MATERIAL), "hasWaveSpeed") is True

    def test_writes_consensus_bnode_to_material_ttl(self, env):
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0],
                                    [10.0, 10.0, 10.0])
        write_catalog(env["material_ttl"], MATERIAL)
        runner = ConsensusRunner(env["om"])
        runner.run(str(MATERIAL), "hasWaveSpeed")
        g = read_graph(env["material_ttl"])
        # Exactly one QV BNode on hasWaveSpeed with source=Consensus
        bnodes = list(g.objects(MATERIAL, DYN.hasWaveSpeed))
        assert len(bnodes) == 1
        bn = bnodes[0]
        assert isinstance(bn, BNode)
        assert str(g.value(bn, DC.source)) == "Consensus"

    def test_consensus_bnode_carries_correct_qv_shape(self, env):
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0],
                                    [10.0, 10.0, 10.0])
        write_catalog(env["material_ttl"], MATERIAL)
        runner = ConsensusRunner(env["om"])
        runner.run(str(MATERIAL), "hasWaveSpeed")
        g = read_graph(env["material_ttl"])
        bn = next(g.objects(MATERIAL, DYN.hasWaveSpeed))
        # rdf:type, unit, quantity_kind exact
        assert (bn, RDF.type, QUDT.QuantityValue) in g
        assert g.value(bn, QUDT.unit) == UNIT["M-PER-SEC"]
        assert g.value(bn, QUDT.hasQuantityKind) == QKDV.Velocity
        # Numeric value and uncertainty present and typed
        nv = g.value(bn, QUDT.numericValue)
        unc = g.value(bn, QUDT.standardUncertainty)
        assert nv is not None and unc is not None
        assert nv.datatype == XSD.double
        # Three equal-σ measurements → mean = arithmetic mean
        assert float(nv) == pytest.approx(4950.0)
        # Combined σ = σ/√n = 10/√3
        import math
        assert float(unc) == pytest.approx(10.0 / math.sqrt(3))

    def test_consensus_has_one_derivedfrom_per_contributing_test(self, env):
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0],
                                    [10.0, 10.0, 10.0])
        write_catalog(env["material_ttl"], MATERIAL)
        runner = ConsensusRunner(env["om"])
        runner.run(str(MATERIAL), "hasWaveSpeed")
        g = read_graph(env["material_ttl"])
        bn = next(g.objects(MATERIAL, DYN.hasWaveSpeed))
        derived = list(g.objects(bn, PROV.wasDerivedFrom))
        assert len(derived) == 3
        derived_uris = {str(d) for d in derived}
        assert derived_uris == {str(DYN.Test0), str(DYN.Test1), str(DYN.Test2)}

    def test_consults_ontology_graph_when_test_omits_material_link(self, env):
        """If a test TTL declares the bar but NOT bar->material, the runner
        must fall back to the ontology graph for the missing triple."""
        # Three tests, none carry the bar->material triple in their files
        for i in range(3):
            folder = env["elastic"] / f"E{i}"; folder.mkdir()
            write_wave_speed_test(
                folder / "t.ttl", URIRef(DYN[f"Test{i}"]),
                BAR, 4950.0, 10.0,
                include_material_link=False,
            )
        # But the ontology graph DOES carry it
        ont_g = Graph()
        ont_g.add((BAR, DYN.hasMaterial, MATERIAL))
        om = StubOM(graph=ont_g)
        write_catalog(env["material_ttl"], MATERIAL)
        runner = ConsensusRunner(om)
        assert runner.run(str(MATERIAL), "hasWaveSpeed") is True


# ============================================================================
# run — rise-time happy path
# ============================================================================

class TestRunRiseTime:

    def test_writes_to_mechanical_testing_individuals_ttl(self, env):
        _make_three_risetime_tests(env, [15.0, 16.0, 14.0], [0.5, 0.5, 0.5])
        write_catalog(env["shaper_ttl"], SHAPER, type_uri=DYN.PulseShaper)
        runner = ConsensusRunner(env["om"])
        assert runner.run(str(SHAPER), "hasRiseTime") is True
        # Confirm the WRITE landed in shaper_ttl, not material_ttl
        assert env["shaper_ttl"].exists()
        assert not env["material_ttl"].exists()

    def test_correct_unit_and_quantity_kind(self, env):
        _make_three_risetime_tests(env, [15.0, 16.0, 14.0], [0.5, 0.5, 0.5])
        write_catalog(env["shaper_ttl"], SHAPER, type_uri=DYN.PulseShaper)
        runner = ConsensusRunner(env["om"])
        runner.run(str(SHAPER), "hasRiseTime")
        g = read_graph(env["shaper_ttl"])
        bn = next(g.objects(SHAPER, DYN.hasRiseTime))
        assert g.value(bn, QUDT.unit) == UNIT.MicroSEC
        assert g.value(bn, QUDT.hasQuantityKind) == QKDV.Time


# ============================================================================
# BNode replacement — Consensus replaced, Literature preserved
# ============================================================================

class TestBnodeReplacement:

    def _seed_catalog_with_literature_and_consensus(self, env):
        """Write a catalog file with both Literature and Consensus BNodes
        on hasWaveSpeed for the target material."""
        g = Graph()
        g.add((MATERIAL, RDF.type, DYN.Material))
        # Literature BNode
        _add_qv_bnode(
            g, MATERIAL, DYN.hasWaveSpeed,
            5000.0, 50.0, UNIT["M-PER-SEC"], QKDV.Velocity,
            source="Literature",
        )
        # Stale Consensus BNode that the runner should replace
        _add_qv_bnode(
            g, MATERIAL, DYN.hasWaveSpeed,
            4800.0, 25.0, UNIT["M-PER-SEC"], QKDV.Velocity,
            source="Consensus",
        )
        env["material_ttl"].parent.mkdir(parents=True, exist_ok=True)
        g.serialize(env["material_ttl"], format="turtle")

    def test_consensus_bnode_replaced(self, env):
        self._seed_catalog_with_literature_and_consensus(env)
        _make_three_wavespeed_tests(env, [4950.0, 4950.0, 4950.0],
                                    [10.0, 10.0, 10.0])
        runner = ConsensusRunner(env["om"])
        runner.run(str(MATERIAL), "hasWaveSpeed")
        g = read_graph(env["material_ttl"])
        # Find all BNodes on hasWaveSpeed, group by source
        bnodes = list(g.objects(MATERIAL, DYN.hasWaveSpeed))
        sources = [str(g.value(bn, DC.source)) for bn in bnodes]
        # Exactly one Consensus BNode (the stale one replaced, not duplicated)
        assert sources.count("Consensus") == 1
        # The Consensus value reflects the new aggregation, not the stale 4800
        consensus_bn = next(bn for bn in bnodes
                            if str(g.value(bn, DC.source)) == "Consensus")
        assert float(g.value(consensus_bn, QUDT.numericValue)) == pytest.approx(4950.0)

    def test_literature_bnode_preserved(self, env):
        self._seed_catalog_with_literature_and_consensus(env)
        _make_three_wavespeed_tests(env, [4950.0, 4950.0, 4950.0],
                                    [10.0, 10.0, 10.0])
        runner = ConsensusRunner(env["om"])
        runner.run(str(MATERIAL), "hasWaveSpeed")
        g = read_graph(env["material_ttl"])
        bnodes = list(g.objects(MATERIAL, DYN.hasWaveSpeed))
        sources = [str(g.value(bn, DC.source)) for bn in bnodes]
        # Literature BNode still present, unchanged
        assert sources.count("Literature") == 1
        lit_bn = next(bn for bn in bnodes
                      if str(g.value(bn, DC.source)) == "Literature")
        assert float(g.value(lit_bn, QUDT.numericValue)) == pytest.approx(5000.0)
        assert float(g.value(lit_bn, QUDT.standardUncertainty)) == pytest.approx(50.0)

    def test_after_run_exactly_two_bnodes_on_property(self, env):
        """After run: one Literature + one Consensus = 2 BNodes total."""
        self._seed_catalog_with_literature_and_consensus(env)
        _make_three_wavespeed_tests(env, [4950.0, 4950.0, 4950.0],
                                    [10.0, 10.0, 10.0])
        runner = ConsensusRunner(env["om"])
        runner.run(str(MATERIAL), "hasWaveSpeed")
        g = read_graph(env["material_ttl"])
        bnodes = list(g.objects(MATERIAL, DYN.hasWaveSpeed))
        assert len(bnodes) == 2

    def test_first_consensus_creates_fresh_bnode_when_none_exists(self, env):
        """No prior Consensus BNode → run creates one without removing
        anything."""
        write_catalog(env["material_ttl"], MATERIAL)  # only the type triple
        _make_three_wavespeed_tests(env, [4950.0, 4950.0, 4950.0],
                                    [10.0, 10.0, 10.0])
        runner = ConsensusRunner(env["om"])
        runner.run(str(MATERIAL), "hasWaveSpeed")
        g = read_graph(env["material_ttl"])
        bnodes = list(g.objects(MATERIAL, DYN.hasWaveSpeed))
        assert len(bnodes) == 1
        assert str(g.value(bnodes[0], DC.source)) == "Consensus"


# ============================================================================
# Test-matching logic (via run/count behavior, not direct _test_matches calls)
# ============================================================================

class TestWaveSpeedMatching:

    def test_no_incident_bar_excludes_test(self, env):
        """A test that has hasMeasuredWaveSpeed but no hasIncidentBar must
        be excluded from the count (the bar -> material chain can't resolve)."""
        # Build a wave-speed test WITHOUT the incident-bar triple
        g = Graph()
        test_uri = URIRef(DYN.OrphanTest)
        g.add((test_uri, RDF.type, DYN.SHPBCompression))
        _add_qv_bnode(g, test_uri, DYN.hasMeasuredWaveSpeed,
                      4950.0, 10.0, UNIT["M-PER-SEC"], QKDV.Velocity)
        folder = env["elastic"] / "orphan"; folder.mkdir()
        g.serialize(folder / "t.ttl", format="turtle")
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 0

    def test_bar_with_no_material_link_excludes_test(self, env):
        """Bar exists but neither test file nor ontology graph has
        bar->material — exclude."""
        for i in range(3):
            folder = env["elastic"] / f"E{i}"; folder.mkdir()
            write_wave_speed_test(
                folder / "t.ttl", URIRef(DYN[f"T{i}"]),
                BAR, 4950.0, 10.0, include_material_link=False,
            )
        # om.graph is empty — no fallback hasMaterial triple
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 0

    def test_bar_pointing_to_different_material_excludes_test(self, env):
        """Bar -> OtherMaterial when caller queries about Material —
        these tests don't count toward Material's consensus."""
        for i in range(3):
            folder = env["elastic"] / f"E{i}"; folder.mkdir()
            write_wave_speed_test(
                folder / "t.ttl", URIRef(DYN[f"T{i}"]),
                BAR, 4950.0, 10.0,
                include_material_link=True, material_uri=OTHER_MATERIAL,
            )
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 0


class TestRiseTimeMatching:

    def test_pulse_shaper_must_match_exactly(self, env):
        """Tests for SHAPER are counted; tests for OTHER_SHAPER are not."""
        # 2 for SHAPER, 1 for OTHER_SHAPER
        for i in range(2):
            f = env["elastic"] / f"S{i}"; f.mkdir()
            write_rise_time_test(f / "t.ttl", URIRef(DYN[f"S{i}"]),
                                 SHAPER, 15.0, 0.5)
        f = env["elastic"] / "Other"; f.mkdir()
        write_rise_time_test(f / "t.ttl", URIRef(DYN.OtherTest),
                             OTHER_SHAPER, 20.0, 0.5)
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(SHAPER), "hasRiseTime") == 2

    def test_no_pulse_shaper_excludes_test(self, env):
        """Test with hasPulseRiseTime but no hasPulseShaper is excluded."""
        g = Graph()
        test_uri = URIRef(DYN.OrphanRise)
        g.add((test_uri, RDF.type, DYN.SHPBCompression))
        _add_qv_bnode(g, test_uri, DYN.hasPulseRiseTime,
                      15.0, 0.5, UNIT.MicroSEC, QKDV.Time)
        folder = env["elastic"] / "orphan"; folder.mkdir()
        g.serialize(folder / "t.ttl", format="turtle")
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(SHAPER), "hasRiseTime") == 0


# ============================================================================
# Robustness — malformed test files don't crash the scan
# ============================================================================

class TestRobustness:

    def test_unreadable_file_skipped(self, env):
        """Three good tests + one bogus file → 3 valid measurements."""
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0],
                                    [10.0, 10.0, 10.0])
        # Drop a non-TTL file masquerading with .ttl extension
        bad = env["elastic"] / "broken"; bad.mkdir()
        (bad / "test.ttl").write_text("this is not turtle")
        runner = ConsensusRunner(env["om"])
        # _extract_from_file logs+continues on parse error
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 3

    def test_test_without_measured_qv_silently_skipped(self, env):
        """A test that matches the bar/material chain but has no
        hasMeasuredWaveSpeed QV is silently skipped (no QV BNode to read)."""
        # 3 valid + 1 matching-but-no-QV
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0],
                                    [10.0, 10.0, 10.0])
        g = Graph()
        test_uri = URIRef(DYN.IncompleteTest)
        g.add((test_uri, RDF.type, DYN.SHPBCompression))
        g.add((test_uri, DYN.hasIncidentBar, BAR))
        g.add((BAR, DYN.hasMaterial, MATERIAL))
        # NO hasMeasuredWaveSpeed
        folder = env["elastic"] / "incomplete"; folder.mkdir()
        g.serialize(folder / "t.ttl", format="turtle")
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 3

    def test_missing_uncertainty_filtered_at_collection(self, env):
        """A test QV without standardUncertainty → extracted as
        ``(value, 0.0, uri)``, then dropped by ``_collect_measurements``'
        ``u > 0`` filter before either ``count_tests`` or ``run`` sees it.

        **Significance:** ``count_tests`` is what ``export_page.py`` uses
        as the trigger threshold (``n >= MIN_CONSENSUS_TESTS and n %
        CONSENSUS_TRIGGER_INTERVAL == 0``). It must report the
        aggregable count, not the raw extracted count — otherwise the
        trigger fires at the wrong threshold and ``run()`` silently
        no-ops because the aggregator's own filter eats the row.
        """
        # 3 valid tests with uncertainties; 1 with QV but no uncertainty
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0],
                                    [10.0, 10.0, 10.0])
        g = Graph()
        test_uri = URIRef(DYN.NoUncTest)
        g.add((test_uri, RDF.type, DYN.SHPBCompression))
        g.add((test_uri, DYN.hasIncidentBar, BAR))
        g.add((BAR, DYN.hasMaterial, MATERIAL))
        _add_qv_bnode(g, test_uri, DYN.hasMeasuredWaveSpeed,
                      4955.0, None, UNIT["M-PER-SEC"], QKDV.Velocity)
        folder = env["elastic"] / "no_unc"; folder.mkdir()
        g.serialize(folder / "t.ttl", format="turtle")
        runner = ConsensusRunner(env["om"])
        # Filter applied at _collect_measurements → count is 3, not 4
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 3
        # run() agrees — only the 3 valid ones are derived from
        write_catalog(env["material_ttl"], MATERIAL)
        assert runner.run(str(MATERIAL), "hasWaveSpeed") is True
        g_out = read_graph(env["material_ttl"])
        bn = next(g_out.objects(MATERIAL, DYN.hasWaveSpeed))
        assert len(list(g_out.objects(bn, PROV.wasDerivedFrom))) == 3
