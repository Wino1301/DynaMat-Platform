"""Unit tests for dynamat.ontology.consensus.consensus_runner.

Workflow layer that wraps the inverse-variance aggregator with TTL I/O.
Tests redirect ``config.{ELASTIC_DIR,SPECIMENS_DIR,ONTOLOGY_DIR}`` and
the open / restricted individuals and specimen roots to a
``tmp_path``-based tree, build small test + catalog TTL files in the
expected layout, and assert the runner discovers / aggregates / writes
back correctly. The ``OntologyManager`` dependency is satisfied by a
lightweight stub exposing ``.graph`` (the bar → material fallback and
the export-control lookup) and ``.namespace_manager``.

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
- An elastic test whose incident or transmitted gauge distance is typed
  ``dyn:DeterminedValue`` (written before roles: a derived ``dc:source``,
  ``"Experimental"`` / ``"Computed"``) is left out of the wave-speed
  consensus; it still counts for the rise time.  Of a gauge holding a
  measured and a determined distance, the measured one is read.
- Wave-speed scans only ``ELASTIC_DIR``; rise-time scans both
  ``ELASTIC_DIR`` and ``SPECIMENS_DIR``.
- The value lands in the user-individuals file that holds the entry
  (whatever its name), else the class's canonical user file; never
  under ``ONTOLOGY_DIR/class_individuals`` (the packaged tree), and an
  individual neither stored nor loaded is skipped.
- The write is surgical: only the target's Consensus ``[ ... ]`` block
  is replaced (or a new one inserted / a statement appended); comments,
  order, number spellings, other individuals and CRLF stay byte-identical,
  and the graph is isomorphic to the whole-file rewrite.  An unhandled
  layout (a labelled ``_:b`` value) falls back to that rewrite with a
  warning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.compare import isomorphic
from rdflib.namespace import RDF, XSD

import dynamat.ontology.consensus.consensus_runner as consensus_module
from dynamat.config import config
from dynamat.ontology.consensus.aggregation import ConsensusResult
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

    Returns a dict with ``elastic``, ``specimens``, ``ontology``,
    ``catalog_dir`` (the packaged ``class_individuals/`` stand-in, which
    the runner must never write), ``user_individuals``,
    ``restricted_individuals``, the canonical user files ``material_ttl``
    and ``shaper_ttl``, and a ready-to-use StubOM."""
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
        "user_individuals": user_individuals,
        "restricted_individuals": restricted_individuals,
        "material_ttl": user_individuals / "material_individuals.ttl",
        "shaper_ttl": user_individuals / "pulse_shaper_individuals.ttl",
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
        # The tests' spread: sample sd of [4950, 4960, 4940] = 10
        # (not the standard error 10/√3; ruled 2026-10-28)
        assert float(unc) == pytest.approx(10.0)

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

    def test_writes_to_pulse_shaper_individuals_ttl(self, env):
        _make_three_risetime_tests(env, [15.0, 16.0, 14.0], [0.5, 0.5, 0.5])
        write_catalog(env["shaper_ttl"], SHAPER, type_uri=DYN.PulseShaper)
        runner = ConsensusRunner(env["om"])
        assert runner.run(str(SHAPER), "hasRiseTime") is True
        # Confirm the WRITE landed in shaper_ttl, not material_ttl
        assert next(read_graph(env["shaper_ttl"]).objects(SHAPER, DYN.hasRiseTime))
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


class TestWaveSpeedGaugeProvenance:
    """An elastic test measures the wave speed only on independently measured gauges (2026-10-26)."""

    @staticmethod
    def _gauge(graph: Graph, gauge: URIRef, source: str | None, role: URIRef | None = None) -> None:
        node = _add_qv_bnode(graph, gauge, DYN.hasDistanceFromSpecimen, 1165.9, 5.0,
                             UNIT.MilliM, QKDV.Length, source=source)
        if role is not None:
            graph.add((node, RDF.type, role))

    def _tests_on(self, env, inc_source: str, trs_source: str,
                  inc_role: URIRef | None = None,
                  catalog: Graph | None = None) -> ConsensusRunner:
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0], [10.0, 10.0, 10.0])
        inc, trs = URIRef(DYN.SG_INC), URIRef(DYN.SG_TRS)
        for i in range(3):
            path = env["elastic"] / f"E{i}" / "test.ttl"
            g = read_graph(path)
            g.add((URIRef(DYN[f"Test{i}"]), DYN.hasIncidentStrainGauge, inc))
            g.add((URIRef(DYN[f"Test{i}"]), DYN.hasTransmissionStrainGauge, trs))
            g.serialize(path, format="turtle")
        catalog = Graph() if catalog is None else catalog   # the catalog entries live in the ontology graph
        self._gauge(catalog, inc, inc_source, inc_role)
        self._gauge(catalog, trs, trs_source)
        return ConsensusRunner(StubOM(catalog))

    def test_measured_distances_count(self, env):
        assert self._tests_on(env, "User", "User").count_tests(str(MATERIAL), "hasWaveSpeed") == 3

    @pytest.mark.parametrize("inc, trs", [("Experimental", "User"), ("User", "Experimental"), ("User", "Computed")])
    def test_a_derived_distance_leaves_the_test_out(self, env, inc, trs):
        """A distance recovered from test timing at an assumed speed would return that speed."""
        runner = self._tests_on(env, inc, trs)
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 0
        assert runner.run(str(MATERIAL), "hasWaveSpeed") is False

    def test_a_determined_distance_leaves_the_test_out(self, env):
        """Typed with its role, the source word does not matter."""
        runner = self._tests_on(env, "User", "User", inc_role=DYN.DeterminedValue)
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 0

    def test_a_measured_distance_is_read_before_a_determined_one(self, env):
        """A gauge holding both: the readers take the measured distance
        (dyn:hasValueRoleOrder), so the test counts."""
        catalog = Graph()
        prop = DYN.hasDistanceFromSpecimen
        catalog.add((prop, DYN.hasValueRole, DYN.MeasuredValue))
        order = BNode()
        Collection(catalog, order, [DYN.MeasuredValue, DYN.DeterminedValue])
        catalog.add((prop, DYN.hasValueRoleOrder, order))
        self._gauge(catalog, URIRef(DYN.SG_INC), None, DYN.DeterminedValue)
        runner = self._tests_on(env, None, "User", inc_role=DYN.MeasuredValue, catalog=catalog)
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 3

    def test_the_rise_time_still_counts(self, env):
        """No gauge distance enters the rise time: a test on derived gauges still informs the shaper."""
        _make_three_risetime_tests(env, [15.0, 15.5, 14.5], [0.5, 0.5, 0.5])
        catalog = Graph()
        self._gauge(catalog, URIRef(DYN.SG_INC), "Experimental")
        for i in range(3):
            path = env["elastic"] / f"R{i}" / "test.ttl"
            g = read_graph(path)
            g.add((URIRef(DYN[f"RiseTest{i}"]), DYN.hasIncidentStrainGauge, URIRef(DYN.SG_INC)))
            g.serialize(path, format="turtle")
        assert ConsensusRunner(StubOM(catalog)).count_tests(str(SHAPER), "hasRiseTime") == 3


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
        # MeasuredTestIndex logs a file it cannot parse and keeps it as empty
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
        ``(value, 0.0, uri)``, then dropped by ``_scan``'s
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
        # Filter applied at _scan → count is 3, not 4
        assert runner.count_tests(str(MATERIAL), "hasWaveSpeed") == 3
        # run() agrees — only the 3 valid ones are derived from
        write_catalog(env["material_ttl"], MATERIAL)
        assert runner.run(str(MATERIAL), "hasWaveSpeed") is True
        g_out = read_graph(env["material_ttl"])
        bn = next(g_out.objects(MATERIAL, DYN.hasWaveSpeed))
        assert len(list(g_out.objects(bn, PROV.wasDerivedFrom))) == 3


# ============================================================================
# Target-file routing — the consensus lands next to the individual, never in src
# ============================================================================

class TestTargetFileRouting:

    def test_shaper_in_user_tree_written_next_to_it_not_into_package(self, env):
        """A pulse shaper the catalog filed in ``pulse_shaper_individuals.ttl``
        gets its rise time there; the packaged ``class_individuals/`` file
        is not touched (the 992f01ac stale-duplicate regression)."""
        packaged = env["catalog_dir"] / "mechanical_testing_individuals.ttl"
        packaged.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n", encoding="utf-8",
        )
        before = packaged.read_bytes()
        user_file = config.USER_INDIVIDUALS_DIR / "pulse_shaper_individuals.ttl"
        write_catalog(user_file, SHAPER, type_uri=DYN.PulseShaper)
        _make_three_risetime_tests(env, [15.0, 16.0, 14.0], [0.5, 0.5, 0.5])

        assert ConsensusRunner(env["om"]).run(str(SHAPER), "hasRiseTime") is True

        assert packaged.read_bytes() == before
        g = read_graph(user_file)
        bn = next(g.objects(SHAPER, DYN.hasRiseTime))
        assert str(g.value(bn, DC.source)) == "Consensus"
        assert (SHAPER, RDF.type, DYN.PulseShaper) in g

    def test_entry_filed_in_another_user_file_updated_in_place(self, env):
        """An entry stored outside its class file (``user_individuals.ttl``)
        is updated where it is; no canonical file is created beside it."""
        other = env["user_individuals"] / "user_individuals.ttl"
        write_catalog(other, SHAPER, type_uri=DYN.PulseShaper)
        _make_three_risetime_tests(env, [15.0, 16.0, 14.0], [0.5, 0.5, 0.5])

        assert ConsensusRunner(env["om"]).run(str(SHAPER), "hasRiseTime") is True

        assert next(read_graph(other).objects(SHAPER, DYN.hasRiseTime))
        assert not env["shaper_ttl"].exists()

    def test_restricted_entry_updated_in_restricted_file(self, env):
        """A controlled material stored in the restricted root keeps its
        consensus there; the open tree gets nothing."""
        restricted = env["restricted_individuals"] / "material_individuals.ttl"
        write_catalog(restricted, MATERIAL)
        env["om"].graph.add((MATERIAL, DYN.isExportControlled, Literal(True)))
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0], [10.0, 10.0, 10.0])

        assert ConsensusRunner(env["om"]).run(str(MATERIAL), "hasWaveSpeed") is True

        assert next(read_graph(restricted).objects(MATERIAL, DYN.hasWaveSpeed))
        assert not env["material_ttl"].exists()

    def test_packaged_only_individual_gets_canonical_user_file(self, env):
        """An individual only in the loaded graph (a packaged fixture) gets
        the class's canonical user file, created on write, with the
        canonical ``dc:`` prefix; the packaged file is untouched."""
        packaged = env["catalog_dir"] / "mechanical_testing_individuals.ttl"
        write_catalog(packaged, SHAPER, type_uri=DYN.PulseShaper)
        before = packaged.read_bytes()
        env["om"].graph.add((SHAPER, RDF.type, DYN.PulseShaper))
        _make_three_risetime_tests(env, [15.0, 16.0, 14.0], [0.5, 0.5, 0.5])

        assert ConsensusRunner(env["om"]).run(str(SHAPER), "hasRiseTime") is True

        assert packaged.read_bytes() == before
        assert next(read_graph(env["shaper_ttl"]).objects(SHAPER, DYN.hasRiseTime))
        assert "@prefix dc: <http://purl.org/dc/terms/>" in env["shaper_ttl"].read_text(
            encoding="utf-8")

    def test_unknown_individual_skipped(self, env):
        """Neither stored in a user file nor loaded: run returns False and
        writes nothing anywhere."""
        _make_three_risetime_tests(env, [15.0, 16.0, 14.0], [0.5, 0.5, 0.5])

        assert ConsensusRunner(env["om"]).run(str(SHAPER), "hasRiseTime") is False

        assert list(env["user_individuals"].iterdir()) == []
        assert list(env["restricted_individuals"].iterdir()) == []
        assert list(env["catalog_dir"].iterdir()) == []


# ============================================================================
# Surgical write — only the target's Consensus block changes in the file
# ============================================================================

CRLF = "\r\n"

#: A hand-kept catalog file: comments, subjects out of rdflib's order,
#: predicates unsorted, a literature block before the consensus one,
#: mixed number spellings (``0.381``, ``2.0E1``, ``"15.5"^^xsd:double``,
#: ``1``, ``14.0``), a string holding Turtle punctuation.  Written CRLF.
HAND_KEPT = """# Lab catalog -- hand-kept comments survive
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix dc: <http://purl.org/dc/terms/> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .
@prefix prov: <http://www.w3.org/ns/prov#> .

# The other shaper comes first (not rdflib's order)
dyn:Shaper_Other a dyn:PulseShaper ;
    dyn:hasThickness [ a qudt:QuantityValue ; qudt:numericValue 0.381 ; qudt:unit unit:MilliM ] ;
    dyn:hasRiseTime [ a qudt:QuantityValue ;
            dc:source "Consensus" ;
            qudt:numericValue 2.0E1 ;
            qudt:unit unit:MicroSEC ] .

dyn:Shaper_PaperShim dyn:hasRiseTime [ a qudt:QuantityValue ;   # literature first
            dc:source "Literature"^^xsd:string ;
            qudt:numericValue "15.5"^^xsd:double ;
            qudt:standardUncertainty 1 ;
            qudt:unit unit:MicroSEC ],
        [ a qudt:QuantityValue ;
            dc:source "Consensus" ;
            qudt:numericValue 14.0 ;
            qudt:unit unit:MicroSEC ;
            prov:wasDerivedFrom dyn:OldTest ] ;
    a dyn:PulseShaper ;
    dyn:hasNote "a [bracket]; and a . dot" .
"""

OLD_BLOCK_START = """[ a qudt:QuantityValue ;
            dc:source "Consensus" ;
            qudt:numericValue 14.0"""
OLD_BLOCK_END = "prov:wasDerivedFrom dyn:OldTest ]"

RESULT = ConsensusResult(
    value=15.25, uncertainty=0.125, standard_error=0.0884, n_tests=2,
    test_uris=[str(DYN.RiseTestB), str(DYN.RiseTestA)],
)


def _crlf(text: str) -> bytes:
    return text.replace("\n", CRLF).encode("utf-8")


def _write_rise_time(runner: ConsensusRunner, path: Path, shaper: URIRef = SHAPER,
                     result: ConsensusResult = RESULT) -> None:
    runner._write_consensus(
        individual_uri=str(shaper), property_name="hasRiseTime", result=result,
        unit_uri=UNIT.MicroSEC, qkdv_uri=QKDV.Time, target_file=path,
    )


def _full_rewrite_graph(runner: ConsensusRunner, original: bytes, tmp: Path,
                        monkeypatch, **kwargs) -> Graph:
    """The graph the pre-splice whole-file rewrite produces on a copy."""
    copy = tmp / "full_rewrite_copy.ttl"
    copy.write_bytes(original)
    with monkeypatch.context() as m:
        m.setattr(consensus_module, "_splice_consensus", lambda *a, **k: None)
        _write_rise_time(runner, copy, **kwargs)
    return read_graph(copy)


class TestSurgicalWrite:

    def test_replace_keeps_every_other_byte(self, env, monkeypatch, caplog):
        """Comments, order, number spellings, CRLF and the other shaper's
        own Consensus block are byte-identical; only the target block changes."""
        path = env["shaper_ttl"]
        original = _crlf(HAND_KEPT)
        path.write_bytes(original)
        runner = ConsensusRunner(env["om"])

        _write_rise_time(runner, path)

        new = path.read_bytes()
        text = original.decode("utf-8")
        start = text.index(OLD_BLOCK_START.replace("\n", CRLF))
        end = text.index(OLD_BLOCK_END) + len(OLD_BLOCK_END)
        prefix, suffix = original[:start], original[end:]
        assert new.startswith(prefix) and new.endswith(suffix)
        block = new[len(prefix):len(new) - len(suffix)].decode("utf-8")
        assert block == CRLF.join([
            "[ a qudt:QuantityValue,",
            "                dyn:DeterminedValue ;",
            '            dc:source "Consensus"^^xsd:string ;',
            "            qudt:hasQuantityKind qkdv:Time ;",
            '            qudt:numericValue "15.25"^^xsd:double ;',
            '            qudt:standardUncertainty "0.125"^^xsd:double ;',
            "            qudt:unit unit:MicroSEC ;",
            "            prov:wasDerivedFrom dyn:RiseTestA,",
            "                dyn:RiseTestB ]",
        ])
        assert new.count(b"\n") == new.count(b"\r\n")
        assert "re-serializing" not in caplog.text  # before the reference copy below warns
        assert isomorphic(read_graph(path),
                          _full_rewrite_graph(runner, original, env["ontology"], monkeypatch))

    def test_other_individuals_untouched(self, env):
        """Several individuals in one file: the other shaper's Consensus
        value is not the target's and stays exactly as stored."""
        path = env["shaper_ttl"]
        path.write_bytes(_crlf(HAND_KEPT))
        _write_rise_time(ConsensusRunner(env["om"]), path)
        g = read_graph(path)
        other = [bn for bn in g.objects(OTHER_SHAPER, DYN.hasRiseTime)]
        assert len(other) == 1
        assert float(g.value(other[0], QUDT.numericValue)) == 20.0
        sources = sorted(str(g.value(bn, DC.source)) for bn in g.objects(SHAPER, DYN.hasRiseTime))
        assert sources == ["Consensus", "Literature"]

    def test_insert_beside_literature_only_adds(self, env, monkeypatch):
        """No Consensus block yet: the new one is inserted; not a byte of
        the original is removed or changed."""
        # Drop the Consensus block (and its comma) outright.
        start = HAND_KEPT.index(",\n        " + OLD_BLOCK_START)
        end = HAND_KEPT.index(OLD_BLOCK_END) + len(OLD_BLOCK_END)
        text = HAND_KEPT[:start] + HAND_KEPT[end:]
        original = _crlf(text)
        path = env["shaper_ttl"]
        path.write_bytes(original)
        runner = ConsensusRunner(env["om"])

        _write_rise_time(runner, path)

        new = path.read_bytes()
        common = next(i for i, (a, b) in enumerate(zip(original, new)) if a != b)
        assert new[common:].endswith(original[common:])
        inserted = new[common:len(new) - (len(original) - common)].decode("utf-8")
        assert "dyn:hasRiseTime [ a qudt:QuantityValue," in inserted
        assert inserted.count("\n") == inserted.count(CRLF)
        assert isomorphic(read_graph(path),
                          _full_rewrite_graph(runner, original, env["ontology"], monkeypatch))

    def test_insert_into_individual_without_the_property(self, env, monkeypatch):
        original = _crlf(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n\n"
            "dyn:Shaper_PaperShim a dyn:PulseShaper ;\n"
            '    dyn:hasNote "n" ;\n'
            "    dyn:hasThickness 1.0 .\n"
        )
        path = env["shaper_ttl"]
        path.write_bytes(original)
        runner = ConsensusRunner(env["om"])

        _write_rise_time(runner, path)

        new = path.read_bytes().decode("utf-8")
        # Missing prefixes added in alphabetical position; hasRiseTime lands
        # between hasNote and hasThickness (rdflib's order), at their indent.
        assert new.startswith(
            "@prefix dc: <http://purl.org/dc/terms/> .\r\n"
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\r\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\r\n")
        assert ('    dyn:hasNote "n" ;\r\n    dyn:hasRiseTime [ a qudt:QuantityValue,\r\n'
                '                dyn:DeterminedValue ;\r\n') in new
        assert new.endswith("    dyn:hasThickness 1.0 .\r\n")
        assert isomorphic(read_graph(path),
                          _full_rewrite_graph(runner, original, env["ontology"], monkeypatch))

    def test_appends_statement_when_file_lacks_the_individual(self, env):
        """A packaged-only shaper whose canonical user file holds other
        entries: a new statement is appended; the original is a byte prefix."""
        env["om"].graph.add((SHAPER, RDF.type, DYN.PulseShaper))
        start = HAND_KEPT.index("dyn:Shaper_PaperShim")
        original = _crlf(HAND_KEPT[:start].rstrip("\n") + "\n")
        env["shaper_ttl"].write_bytes(original)
        _make_three_risetime_tests(env, [15.0, 16.0, 14.0], [0.5, 0.5, 0.5])

        assert ConsensusRunner(env["om"]).run(str(SHAPER), "hasRiseTime") is True

        new = env["shaper_ttl"].read_bytes()
        assert new.startswith(original)
        assert new[len(original):].startswith(b"\r\ndyn:Shaper_PaperShim dyn:hasRiseTime [ a ")
        assert next(read_graph(env["shaper_ttl"]).objects(SHAPER, DYN.hasRiseTime))

    def test_one_line_block_stays_on_one_line(self, env):
        original = (
            "@prefix dc: <http://purl.org/dc/terms/> .\n"
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix qudt: <http://qudt.org/schema/qudt/> .\n\n"
            'dyn:Shaper_PaperShim dyn:hasRiseTime [ a qudt:QuantityValue ; dc:source "Consensus" ; '
            "qudt:numericValue 1.0 ] .\n"
        ).encode("utf-8")
        path = env["shaper_ttl"]
        path.write_bytes(original)
        _write_rise_time(ConsensusRunner(env["om"]), path)
        new = path.read_bytes().decode("utf-8")
        statement = [line for line in new.splitlines() if line.startswith("dyn:Shaper_PaperShim")]
        assert len(statement) == 1
        assert statement[0].endswith("prov:wasDerivedFrom dyn:RiseTestA, dyn:RiseTestB ] .")
        assert "\r" not in new

    def test_restricted_entry_edited_in_place(self, env):
        """Export-controlled material in the restricted root: run() edits
        its block there surgically; the open tree gets nothing."""
        restricted = env["restricted_individuals"] / "material_individuals.ttl"
        original = _crlf(
            "@prefix dc: <http://purl.org/dc/terms/> .\n"
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
            "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
            "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\n"
            "# controlled -- local only\n"
            "dyn:Al6061_T6 a dyn:Material ;\n"
            "    dyn:isExportControlled true ;\n"
            "    dyn:hasWaveSpeed [ a qudt:QuantityValue ;\n"
            '            dc:source "Consensus"^^xsd:string ;\n'
            "            qudt:numericValue 4.9E3 ] .\n"
            "\n"
            "dyn:SS316 a dyn:Material .\n"
        )
        restricted.write_bytes(original)
        env["om"].graph.add((MATERIAL, DYN.isExportControlled, Literal(True)))
        _make_three_wavespeed_tests(env, [4950.0, 4960.0, 4940.0], [10.0, 10.0, 10.0])

        assert ConsensusRunner(env["om"]).run(str(MATERIAL), "hasWaveSpeed") is True

        new = restricted.read_bytes()
        head = original[:original.index(b"[ a qudt:QuantityValue")]
        tail = original[original.index(b"4.9E3 ]") + len(b"4.9E3 ]"):]
        assert new.startswith(head) and new.endswith(tail)
        assert b"qudt:numericValue \"4950.0\"^^xsd:double" in new
        assert not env["material_ttl"].exists()

    def test_unhandled_layout_falls_back_to_full_rewrite(self, env, monkeypatch, caplog):
        """A Consensus value written as a labelled blank node cannot be
        matched to a [ ... ] block: the whole file is re-serialized (with a
        warning) and the value is still right."""
        original = (
            "@prefix dc: <http://purl.org/dc/terms/> .\n"
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix qudt: <http://qudt.org/schema/qudt/> .\n\n"
            "# this comment is lost by the fallback\n"
            "dyn:Shaper_PaperShim a dyn:PulseShaper ; dyn:hasRiseTime _:c1 .\n"
            '_:c1 a qudt:QuantityValue ; dc:source "Consensus" ; qudt:numericValue 1.0 .\n'
        ).encode("utf-8")
        path = env["shaper_ttl"]
        path.write_bytes(original)
        runner = ConsensusRunner(env["om"])

        with caplog.at_level("WARNING"):
            _write_rise_time(runner, path)

        assert "re-serializing the whole file" in caplog.text
        assert b"this comment is lost" not in path.read_bytes()
        g = read_graph(path)
        values = [float(g.value(bn, QUDT.numericValue)) for bn in g.objects(SHAPER, DYN.hasRiseTime)]
        assert values == [15.25]
        assert isomorphic(g, _full_rewrite_graph(runner, original, env["ontology"], monkeypatch))


# ============================================================================
# Rise time per bar system (2026-11-20)
# ============================================================================

DCS_BAR = URIRef(DYN["IncidentBar_DCS"])


def _rise_tests_on(env, bar, values, start=0, unc=1.0):
    """Rise-time tests on *bar* (``None``: no incident bar) for SHAPER."""
    for i, v in enumerate(values, start):
        folder = env["elastic"] / f"B{i}"
        folder.mkdir()
        write_rise_time_test(folder / "test.ttl", URIRef(DYN[f"BarRise{i}"]), SHAPER, v, unc)
        if bar is not None:
            g = read_graph(folder / "test.ttl")
            g.add((URIRef(DYN[f"BarRise{i}"]), DYN.hasIncidentBar, bar))
            g.serialize(folder / "test.ttl", format="turtle")


def _rise_values(path):
    """Consensus rise-time values on SHAPER: {tag or None: value}."""
    g = read_graph(path)
    out = {}
    for node in g.objects(SHAPER, DYN.hasRiseTime):
        if str(g.value(node, DC.source)) == "Consensus":
            tag = g.value(node, DYN.forIncidentBar)
            out[tag] = float(g.value(node, QUDT.numericValue))
    return out


class TestRiseTimePerBarSystem:

    def test_each_bar_system_gets_its_own_tagged_value(self, env):
        write_catalog(env["shaper_ttl"], SHAPER, DYN.PulseShaper)
        _rise_tests_on(env, BAR, [20.0, 20.0, 20.0])
        _rise_tests_on(env, DCS_BAR, [30.0, 30.0, 30.0], start=3)
        assert ConsensusRunner(env["om"]).run(str(SHAPER), "hasRiseTime") is True
        assert _rise_values(env["shaper_ttl"]) == {BAR: pytest.approx(20.0), DCS_BAR: pytest.approx(30.0)}

    def test_counts_are_scoped_to_the_bar_system(self, env):
        _rise_tests_on(env, BAR, [20.0, 21.0])
        _rise_tests_on(env, DCS_BAR, [30.0], start=2)
        runner = ConsensusRunner(env["om"])
        assert runner.count_tests(str(SHAPER), "hasRiseTime") == 3
        assert runner.count_tests(str(SHAPER), "hasRiseTime", str(BAR)) == 2
        assert runner.count_tests(str(SHAPER), "hasRiseTime", str(DCS_BAR)) == 1

    def test_a_bar_system_run_leaves_the_others_and_replaces_the_pooled_value(self, env):
        write_catalog(env["shaper_ttl"], SHAPER, DYN.PulseShaper)
        _rise_tests_on(env, None, [10.0, 10.0, 10.0])
        runner = ConsensusRunner(env["om"])
        assert runner.run(str(SHAPER), "hasRiseTime") is True          # the legacy pooled value
        assert _rise_values(env["shaper_ttl"]) == {None: pytest.approx(10.0)}
        for child in env["elastic"].iterdir():                        # the same shots, now with bars
            for f in child.iterdir():
                f.unlink()
            child.rmdir()
        _rise_tests_on(env, BAR, [20.0, 20.0, 20.0])
        _rise_tests_on(env, DCS_BAR, [30.0, 30.0, 30.0], start=3)
        assert runner.run(str(SHAPER), "hasRiseTime", bar_system=str(DCS_BAR)) is True
        assert _rise_values(env["shaper_ttl"]) == {DCS_BAR: pytest.approx(30.0)}
        assert runner.run(str(SHAPER), "hasRiseTime", bar_system=str(BAR)) is True
        assert _rise_values(env["shaper_ttl"]) == {BAR: pytest.approx(20.0), DCS_BAR: pytest.approx(30.0)}
        _rise_tests_on(env, DCS_BAR, [36.0, 36.0, 36.0], start=6)
        assert runner.run(str(SHAPER), "hasRiseTime", bar_system=str(DCS_BAR)) is True
        assert _rise_values(env["shaper_ttl"]) == {BAR: pytest.approx(20.0), DCS_BAR: pytest.approx(33.0)}

    def test_tests_without_a_bar_keep_the_untagged_value(self, env):
        write_catalog(env["shaper_ttl"], SHAPER, DYN.PulseShaper)
        _rise_tests_on(env, None, [10.0, 10.0, 10.0])
        _rise_tests_on(env, BAR, [20.0, 20.0, 20.0], start=3)
        assert ConsensusRunner(env["om"]).run(str(SHAPER), "hasRiseTime") is True
        assert _rise_values(env["shaper_ttl"]) == {None: pytest.approx(10.0), BAR: pytest.approx(20.0)}
