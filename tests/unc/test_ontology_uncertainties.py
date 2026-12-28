"""Tests for uncertainty values defined in ontology TTL individuals.

Validates that:
- All material QV properties carry qudt:standardUncertainty
- Bar individuals have QV BNodes with uncertainties
- Strain gauge individuals have gauge factor uncertainty
- Uncertainty values match the expected relative budgets
- Every wave speed of every catalog material carries the budget of its
  origin: the GUM propagation of the record's own E and density when it
  was derived as sqrt(E/rho), the spread of the tests it names when it is
  a consensus
- Every measured property of every catalog material carries a plausible
  uncertainty; only a cited literature yield strength, K or n may have
  none, when its source states none

The catalog-wide checks take their materials from the catalog itself, so
a new material is checked without an edit here.  A failure names every
material and value at fault.

A material a lab's catalog does not hold is skipped, not failed.
"""

import math

import pytest
from rdflib import DCTERMS, PROV, RDF, Graph, Namespace, URIRef

from dynamat.ontology.qudt.qudt_converter import QUDTConverter

# Every assertion here reads lab individuals (materials, bars, strain
# gauges) from the user-data tree, which is a separate repository and is
# absent on CI and on a fresh clone.  Skip the module there instead of
# failing; it runs wherever the data tree is present.
pytestmark = pytest.mark.usefixtures("require_user_materials")

QUDT = Namespace("http://qudt.org/schema/qudt/")
DYN = Namespace("https://dynamat.utep.edu/ontology#")


# ============================================================================
# Helpers
# ============================================================================

def _require_material(graph, mat_uri):
    """Skip the calling test when the catalog does not hold ``mat_uri``."""
    if (mat_uri, None, None) not in graph:
        pytest.skip(f"{str(mat_uri).split('#')[1]} is not in this catalog")


def _catalog_materials(ontology_manager):
    """Return every material URI of the loaded catalog, sorted."""
    return sorted({
        URIRef(m["material"])
        for m in ontology_manager.domain_queries.get_available_materials()
    })


def _qv_nodes(graph, subject):
    """Return ``(property, qv_node)`` for every QuantityValue on ``subject``.

    A property may hold several values (one per reference, or an entered
    value beside a consensus); each is returned.
    """
    return sorted(
        (p, o) for p, o in graph.predicate_objects(subject)
        if graph.value(o, QUDT.numericValue) is not None
    )


def _is_consensus(graph, node):
    """Whether a QV node was written by the ConsensusRunner."""
    return str(graph.value(node, DCTERMS.source)) == "Consensus"


def _entered(graph, subject, prop):
    """Return the QV nodes of ``prop`` that a person entered (no consensus)."""
    return [o for p, o in _qv_nodes(graph, subject)
            if p == prop and not _is_consensus(graph, o)]


def _get_qv_uncertainty(graph, subject_uri, property_uri):
    """Extract qudt:standardUncertainty from a QV BNode."""
    query = f"""
    PREFIX qudt: <http://qudt.org/schema/qudt/>
    SELECT ?val ?unc WHERE {{
        <{subject_uri}> <{property_uri}> ?qv .
        ?qv qudt:numericValue ?val .
        OPTIONAL {{ ?qv qudt:standardUncertainty ?unc }}
    }}
    """
    results = list(graph.query(query))
    if not results:
        return None, None
    row = results[0]
    val = float(row[0]) if row[0] is not None else None
    unc = float(row[1]) if row[1] is not None else None
    return val, unc


# ============================================================================
# Material property uncertainties
# ============================================================================

# The flat schedule assigned on 2026-03-25 (4e482ba9) to the literature
# values of that day.  It pins those entries only; a later material carries
# the budget of its own source and needs no line here.
# (material_uri, property_name, expected_rel_percent)
_MATERIAL_BUDGET = [
    # Al6061-T6
    (DYN.Al6061_T6, DYN.hasElasticModulus, 3.0),
    (DYN.Al6061_T6, DYN.hasDensity, 0.5),
    (DYN.Al6061_T6, DYN.hasSpecificHeat, 2.0),
    (DYN.Al6061_T6, DYN.hasThermalConductivity, 3.0),
    (DYN.Al6061_T6, DYN.hasMeltingPoint, 1.0),
    (DYN.Al6061_T6, DYN.hasPoissonsRatio, 3.0),
    # Al7075-T6
    (DYN.Al7075_T6, DYN.hasElasticModulus, 3.0),
    (DYN.Al7075_T6, DYN.hasDensity, 0.5),
    # A356
    (DYN.A356, DYN.hasElasticModulus, 3.0),
    (DYN.A356, DYN.hasDensity, 0.5),
    # SS316
    (DYN.SS316, DYN.hasElasticModulus, 3.0),
    (DYN.SS316, DYN.hasDensity, 0.5),
    # C350 Maraging
    (DYN.C350_Maraging, DYN.hasElasticModulus, 3.0),
    (DYN.C350_Maraging, DYN.hasDensity, 0.5),
    # CU101
    (DYN.CU101, DYN.hasElasticModulus, 3.0),
    (DYN.CU101, DYN.hasDensity, 0.5),
    # Entered wave speeds of the same schedule
    (DYN.Al6061_T6, DYN.hasWaveSpeed, 1.0),
    (DYN.A356, DYN.hasWaveSpeed, 1.0),
    (DYN.SS316, DYN.hasWaveSpeed, 1.0),
    (DYN.C350_Maraging, DYN.hasWaveSpeed, 1.0),
    (DYN.CU101, DYN.hasWaveSpeed, 1.0),
]


class TestMaterialUncertainties:
    """All material QV properties must carry standardUncertainty."""

    @pytest.mark.parametrize("mat_uri,prop_uri,expected_pct", _MATERIAL_BUDGET,
                             ids=[f"{str(m).split('#')[1]}_{str(p).split('#')[1]}"
                                  for m, p, _ in _MATERIAL_BUDGET])
    def test_material_uncertainty_budget(self, ontology_manager, mat_uri, prop_uri, expected_pct):
        graph = ontology_manager.graph
        _require_material(graph, mat_uri)
        nodes = _entered(graph, mat_uri, prop_uri)
        assert nodes, f"Missing numeric value for {prop_uri}"
        for node in nodes:
            val, unc, _ = _read_qv(graph, node)
            assert unc is not None, f"Missing standardUncertainty for {prop_uri}"
            assert unc > 0, "Uncertainty must be positive"
            actual_pct = (unc / abs(val)) * 100
            assert actual_pct == pytest.approx(expected_pct, abs=0.1), \
                f"Expected {expected_pct}% rel unc, got {actual_pct:.2f}%"


# ============================================================================
# Wave speed: each value carries the budget of its origin
# ============================================================================

# A material may hold several wave speeds: one a person set (literature or a
# derivation) and one determined by the consensus of the lab's tests.  Each
# is checked by its own origin:
# - derived from the record's own entries, c = sqrt(E / rho): to first order
#   with E and rho uncorrelated,
#   u_c / c = 1/2 * sqrt((u_E / E)**2 + (u_rho / rho)**2);
# - consensus: it must name the tests it was computed from.  Its uncertainty
#   is their scaled MAD, so no fixed percentage applies;
# - any other set value: the plausibility check below, and the 2026-03-25
#   schedule above where it applies.

# What the citation of a derived wave speed states.
_DERIVED_CITATION = "sqrt(E/rho)"

# A stored wave speed within this relative distance of sqrt(E/rho) was
# derived from the record's E and density.  Derived entries are stored
# rounded to 0.1 m/s (<= 2e-5 relative near 5000 m/s); the nearest
# literature entry, Al6061-T6 at 5050 m/s against sqrt(E/rho) = 5051.6
# m/s, sits 3e-4 away.
_DERIVED_REL_TOL = 1e-4


def _read_qv(graph, node):
    """Return ``(value, uncertainty, unit_uri)`` of a QV node."""
    unc = graph.value(node, QUDT.standardUncertainty)
    unit = graph.value(node, QUDT.unit)
    return (
        float(graph.value(node, QUDT.numericValue)),
        float(unc) if unc is not None else None,
        str(unit) if unit is not None else None,
    )


def _derived_wave_speeds(graph, converter, subject):
    """Return ``(sqrt(E/rho) in m/s, propagated relative uncertainty in %)``.

    One entry per pair of an entered elastic modulus and density.
    """
    derived = []
    for e_node in _entered(graph, subject, DYN.hasElasticModulus):
        for rho_node in _entered(graph, subject, DYN.hasDensity):
            e, u_e, e_unit = _read_qv(graph, e_node)
            rho, u_rho, rho_unit = _read_qv(graph, rho_node)
            if u_e is None or u_rho is None:
                continue
            derived.append((
                math.sqrt(converter.to_si(e, e_unit) / converter.to_si(rho, rho_unit)),
                50 * math.hypot(u_e / e, u_rho / rho),
            ))
    return derived


def _wave_speed_problem(graph, converter, subject, node):
    """Return why a wave speed does not fit its origin, or ``None``."""
    c, u_c, unit = _read_qv(graph, node)
    if u_c is None or u_c <= 0:
        return f"{c} has no positive standardUncertainty"

    if _is_consensus(graph, node):
        activity = graph.value(node, PROV.wasGeneratedBy)
        if (activity, RDF.type, DYN.ConsensusActivity) not in graph:
            return f"consensus {c} names no ConsensusActivity"
        if (activity, PROV.wasInformedBy, None) not in graph:
            return f"consensus {c} names no contributing test"
        return None

    c_si = converter.to_si(c, unit)
    matching = [pct for speed, pct in _derived_wave_speeds(graph, converter, subject)
                if abs(c_si - speed) / speed <= _DERIVED_REL_TOL]
    if not matching:
        if _DERIVED_CITATION in str(graph.value(node, DCTERMS.bibliographicCitation)):
            return f"{c} is cited as {_DERIVED_CITATION} but the entered E and density give another value"
        return None
    actual_pct = u_c / abs(c) * 100
    if not any(actual_pct == pytest.approx(pct, abs=0.1) for pct in matching):
        return (f"{c} is {_DERIVED_CITATION}: expected {matching[0]:.2f}% rel unc, "
                f"got {actual_pct:.2f}%")
    return None


class TestWaveSpeedUncertainty:
    """Every wave speed, set or determined, carries the budget of its origin."""

    def test_every_wave_speed_fits_its_origin(self, ontology_manager):
        graph = ontology_manager.graph
        converter = QUDTConverter(ontology_manager.qudt_manager)
        checked, problems = 0, []
        for material in _catalog_materials(ontology_manager):
            for prop, node in _qv_nodes(graph, material):
                if prop != DYN.hasWaveSpeed:
                    continue
                checked += 1
                problem = _wave_speed_problem(graph, converter, material, node)
                if problem:
                    problems.append(f"{material.split('#')[-1]}: {problem}")
        if not checked:
            pytest.skip("no material of this catalog has a wave speed")
        assert not problems, "\n".join(problems)

    # E = 200 GPa +/- 3 %, rho = 8000 kg/m3 +/- 0.5 %: c = 5000 m/s +/- 1.52 %
    @pytest.mark.parametrize("wave_speed,expected", [
        ('"5000"^^xsd:double ; qudt:standardUncertainty 76.0', None),
        ('"5000"^^xsd:double ; qudt:standardUncertainty 50.0', "expected 1.52%"),
        ('"5000"^^xsd:double', "no positive standardUncertainty"),
        ('"5100"^^xsd:double ; qudt:standardUncertainty 77.0 ; '
         'dc:bibliographicCitation "Derived: sqrt(E/rho)"', "give another value"),
        ('"5100"^^xsd:double ; qudt:standardUncertainty 100.0 ; dc:source "Literature"', None),
        ('"5090"^^xsd:double ; qudt:standardUncertainty 7.0 ; dc:source "Consensus" ; '
         'prov:wasGeneratedBy [ a dyn:ConsensusActivity ; prov:wasInformedBy dyn:T1 ]', None),
        ('"5090"^^xsd:double ; qudt:standardUncertainty 7.0 ; dc:source "Consensus" ; '
         'prov:wasGeneratedBy [ a dyn:ConsensusActivity ]', "no contributing test"),
    ], ids=["derived", "derived_understated", "no_uncertainty", "derived_stale",
            "literature", "consensus", "consensus_without_tests"])
    def test_the_rule_itself(self, ontology_manager, wave_speed, expected):
        graph = Graph().parse(format="turtle", data=f"""
            @prefix dyn: <{DYN}> . @prefix qudt: <{QUDT}> . @prefix prov: <{PROV}> .
            @prefix dc: <{DCTERMS}> .
            @prefix unit: <http://qudt.org/vocab/unit/> .
            @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
            dyn:M dyn:hasElasticModulus [ qudt:numericValue 200000.0 ;
                    qudt:standardUncertainty 6000.0 ; qudt:unit unit:MegaPA ] ;
                dyn:hasDensity [ qudt:numericValue 8.0 ;
                    qudt:standardUncertainty 0.04 ; qudt:unit unit:GM-PER-CentiM3 ] ;
                dyn:hasWaveSpeed [ qudt:unit unit:M-PER-SEC ; qudt:numericValue {wave_speed} ] .
        """)
        problem = _wave_speed_problem(
            graph, QUDTConverter(ontology_manager.qudt_manager), DYN.M,
            graph.value(DYN.M, DYN.hasWaveSpeed))
        assert problem is None if expected is None else expected in problem


# ============================================================================
# Every catalog material: plausible uncertainty on every measured property
# ============================================================================

# Smallest plausible relative uncertainty (%).  The tightest real entries
# are densities at ~0.13 %; an uncertainty entered in a unit 1000x larger
# than the value's (e.g. GPa against an MPa value) lands near 0.001 %.
_MIN_REL_UNC_PCT = 0.05

# The power law of a material (sigma_y, K, n), quoted from papers and data
# sheets that mostly state no uncertainty.  The shot predictor reads the
# values alone and no uncertainty budget uses them, so a cited literature
# value may leave it out: an invented one would be worse than none.
_UNCERTAINTY_OPTIONAL = {
    DYN.hasYieldStrength,
    DYN.hasHardeningConstant,
    DYN.hasHardeningExponent,
}

# Known catalog entries to revise (data repo, not platform code), keyed by
# (material, property).  The test ignores these but fails once one of
# them is corrected, so the entry must then be removed from this table.
_KNOWN_CATALOG_ISSUES: dict = {
    # Empty since 2026-10-13: ST1018's elastic-modulus uncertainty was
    # stored in GPa against an MPa value (0.0012 %; corrected to 2413.165
    # MPa), and the assumed Taylor-Quinney 0.9 on Al7075-T6, Al2024-T4,
    # ST1018 and ST4140 had no uncertainty (now 0.1/sqrt(3) = 0.057735, a
    # rectangular 0.8-1.0 band, the GUM type-B treatment the strain-gauge
    # factors above use).
}


def _uncertainty_problem(graph, prop, node):
    """Return why the uncertainty of a value of ``prop`` is implausible, or ``None``."""
    val = float(graph.value(node, QUDT.numericValue))
    unc = graph.value(node, QUDT.standardUncertainty)
    if unc is None:
        if (prop in _UNCERTAINTY_OPTIONAL
                and str(graph.value(node, DCTERMS.source)) == "Literature"
                and graph.value(node, DCTERMS.bibliographicCitation) is not None):
            return None
        return "no standardUncertainty"
    if not float(unc) > 0:
        return f"uncertainty {float(unc)} is not positive"
    rel_pct = float(unc) / abs(val) * 100 if val else math.inf
    if rel_pct < _MIN_REL_UNC_PCT:
        return (f"{rel_pct:.4f}% rel unc is below the {_MIN_REL_UNC_PCT}% "
                f"plausibility floor (unit slip?)")
    return None


class TestCatalogMaterialUncertainties:
    """Every measured value of every catalog material carries a plausible uncertainty."""

    def test_every_value_has_plausible_uncertainty(self, ontology_manager):
        graph = ontology_manager.graph
        problems, still_open = [], set()
        for material in _catalog_materials(ontology_manager):
            for prop, node in _qv_nodes(graph, material):
                problem = _uncertainty_problem(graph, prop, node)
                if not problem:
                    continue
                if (material, prop) in _KNOWN_CATALOG_ISSUES:
                    still_open.add((material, prop))
                else:
                    problems.append(f"{material.split('#')[-1]} {prop.split('#')[-1]}: {problem}")
        assert not problems, f"{len(problems)} values:\n" + "\n".join(problems)
        fixed = set(_KNOWN_CATALOG_ISSUES) - still_open
        assert not fixed, f"corrected, remove from _KNOWN_CATALOG_ISSUES: {fixed}"

    @pytest.mark.parametrize("prop,rest,expected", [
        (DYN.hasHardeningConstant, 'dc:source "Literature" ; dc:bibliographicCitation "A paper"', None),
        (DYN.hasHardeningConstant, 'dc:source "Literature"', "no standardUncertainty"),
        (DYN.hasHardeningConstant, 'dc:source "User" ; dc:bibliographicCitation "A note"',
         "no standardUncertainty"),
        (DYN.hasDensity, 'dc:source "Literature" ; dc:bibliographicCitation "A paper"',
         "no standardUncertainty"),
        (DYN.hasHardeningConstant, 'dc:source "Literature" ; dc:bibliographicCitation "A paper" ; '
         'qudt:standardUncertainty 0.001', "plausibility floor"),
    ], ids=["cited_literature", "uncited", "user", "budgeted_property", "unit_slip"])
    def test_the_rule_itself(self, prop, rest, expected):
        graph = Graph().parse(format="turtle", data=f"""
            @prefix qudt: <{QUDT}> . @prefix dc: <{DCTERMS}> .
            <{DYN.M}> <{prop}> [ qudt:numericValue 400.0 ; {rest} ] .
        """)
        problem = _uncertainty_problem(graph, prop, graph.value(DYN.M, prop))
        assert problem is None if expected is None else expected in problem


# ============================================================================
# Bar individual uncertainties
# ============================================================================

_BAR_INDIVIDUALS = [
    DYN.StrikerBar_SC350_18in_0375in,
    DYN.StrikerBar_SC350_12in_0375in,
    DYN.IncidentBar_SC350_8ft_0375in,
    DYN.TransmissionBar_SC350_6ft_0375in,
]

_BAR_PROPERTIES = [
    DYN.hasOriginalLength,
    DYN.hasOriginalDiameter,
    DYN.hasOriginalCrossSection,
]


class TestBarUncertainties:
    """Bar dimensional properties must be QV nodes with uncertainty."""

    @pytest.mark.parametrize("bar_uri", _BAR_INDIVIDUALS,
                             ids=[str(u).split('#')[1] for u in _BAR_INDIVIDUALS])
    @pytest.mark.parametrize("prop_uri", _BAR_PROPERTIES,
                             ids=[str(u).split('#')[1] for u in _BAR_PROPERTIES])
    def test_bar_has_uncertainty(self, ontology_manager, bar_uri, prop_uri):
        val, unc = _get_qv_uncertainty(ontology_manager.graph, str(bar_uri), str(prop_uri))
        assert val is not None, f"Missing value for {bar_uri} {prop_uri}"
        assert unc is not None, f"Missing uncertainty for {bar_uri} {prop_uri}"
        assert unc > 0

    def test_incident_bar_label_says_8ft(self, ontology_manager):
        # Regression: incident bar label was previously incorrectly "6ft".
        query = """
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?label WHERE {
            dyn:IncidentBar_SC350_8ft_0375in rdfs:label ?label .
        }
        """
        results = list(ontology_manager.graph.query(query))
        assert len(results) == 1
        label = str(results[0][0])
        assert "8ft" in label, f"Label should contain '8ft', got: {label}"

    def test_cross_section_uncertainty_consistent_with_diameter(self, ontology_manager):
        # A = pi*d**2/4  =>  u_A = A * 2 * (u_d / d)
        bar = str(DYN.IncidentBar_SC350_8ft_0375in)
        d_val, d_unc = _get_qv_uncertainty(ontology_manager.graph, bar, str(DYN.hasOriginalDiameter))
        a_val, a_unc = _get_qv_uncertainty(ontology_manager.graph, bar, str(DYN.hasOriginalCrossSection))

        assert d_val and d_unc and a_val and a_unc
        expected_a_unc = a_val * 2.0 * (d_unc / d_val)
        assert a_unc == pytest.approx(expected_a_unc, rel=0.01)


# ============================================================================
# Strain gauge uncertainties
# ============================================================================

class TestGaugeUncertainties:
    """Strain gauge individuals must have gauge factor uncertainty."""

    @pytest.mark.parametrize("gauge_uri", [
        DYN.StrainGauge_SHPB_001,
        DYN.StrainGauge_SHPB_002,
    ], ids=["incident_gauge", "transmission_gauge"])
    def test_gauge_factor_has_uncertainty(self, ontology_manager, gauge_uri):
        val, unc = _get_qv_uncertainty(
            ontology_manager.graph, str(gauge_uri), str(DYN.hasGaugeFactor)
        )
        assert val is not None
        assert unc is not None
        assert unc > 0
        # Manufacturer tolerance: 0.003 * GF / sqrt(3)
        expected = 0.003 * val / (3 ** 0.5)
        assert unc == pytest.approx(expected, rel=0.05)
