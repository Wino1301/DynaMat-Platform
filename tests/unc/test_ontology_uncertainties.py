"""Tests for uncertainty values defined in ontology TTL individuals.

Validates that:
- All material QV properties carry qudt:standardUncertainty
- Bar individuals have QV BNodes with uncertainties
- Strain gauge individuals have gauge factor uncertainty
- Uncertainty values match the expected relative budgets
- A material wave speed carries the budget of its origin: 1 % for a
  literature value, or the GUM propagation of the record's own E and
  density budgets when the value was derived as sqrt(E/rho)
"""

import math

import pytest
from rdflib import Namespace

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
]


class TestMaterialUncertainties:
    """All material QV properties must carry standardUncertainty."""

    @pytest.mark.parametrize("mat_uri,prop_uri,expected_pct", _MATERIAL_BUDGET,
                             ids=[f"{str(m).split('#')[1]}_{str(p).split('#')[1]}"
                                  for m, p, _ in _MATERIAL_BUDGET])
    def test_material_uncertainty_budget(self, ontology_manager, mat_uri, prop_uri, expected_pct):
        val, unc = _get_qv_uncertainty(ontology_manager.graph, str(mat_uri), str(prop_uri))
        assert val is not None, f"Missing numeric value for {prop_uri}"
        assert unc is not None, f"Missing standardUncertainty for {prop_uri}"
        assert unc > 0, f"Uncertainty must be positive"
        actual_pct = (unc / abs(val)) * 100
        assert actual_pct == pytest.approx(expected_pct, abs=0.1), \
            f"Expected {expected_pct}% rel unc, got {actual_pct:.2f}%"


# ============================================================================
# Material wave speed: literature budget or propagated from E and density
# ============================================================================

# The flat budgets above were assigned on 2026-03-25 (4e482ba9) when every
# catalog material carried literature values: E 3 %, wave speed 1 %,
# density 0.5 %.  A wave speed the lab derives from the record's own
# entries, c = sqrt(E / rho), cannot be that certain: to first order with
# E and rho uncorrelated, u_c / c = 1/2 * sqrt((u_E / E)**2 + (u_rho / rho)**2),
# which is 1.52 % on the 3 % / 0.5 % schedule.  Al7075-T6 was re-entered
# that way on 2026-10-07 (data repo 91d9739db: 5051.3 +/- 76.8 m/s,
# replacing the literature 5047 +/- 50.47 m/s), and a flat 1 % pin would
# demand an understated uncertainty.  The rule below accepts each origin
# with its own budget and still fails a derived value whose uncertainty
# was not propagated.
_WAVE_SPEED_MATERIALS = [
    DYN.Al6061_T6,
    DYN.Al7075_T6,
    DYN.A356,
    DYN.SS316,
    DYN.C350_Maraging,
    DYN.CU101,
]

# Relative budget (%) of a literature wave speed (2026-03-25 schedule).
_LITERATURE_WAVE_SPEED_PCT = 1.0

# A stored wave speed within this relative distance of sqrt(E/rho) was
# derived from the record's E and density.  Derived entries are stored
# rounded to 0.1 m/s (<= 2e-5 relative near 5000 m/s); the nearest
# literature entry, Al6061-T6 at 5050 m/s against sqrt(E/rho) = 5051.6
# m/s, sits 3e-4 away.
_DERIVED_REL_TOL = 1e-4


def _get_qv(graph, subject, prop):
    """Return ``(value, uncertainty, unit_uri)`` of a QV node, or Nones."""
    node = graph.value(subject, prop)
    if node is None:
        return None, None, None
    val = graph.value(node, QUDT.numericValue)
    unc = graph.value(node, QUDT.standardUncertainty)
    unit = graph.value(node, QUDT.unit)
    return (
        float(val) if val is not None else None,
        float(unc) if unc is not None else None,
        str(unit) if unit is not None else None,
    )


class TestWaveSpeedUncertainty:
    """A wave speed carries the budget of its origin (see block comment)."""

    @pytest.mark.parametrize("mat_uri", _WAVE_SPEED_MATERIALS,
                             ids=[str(m).split('#')[1] for m in _WAVE_SPEED_MATERIALS])
    def test_wave_speed_budget(self, ontology_manager, mat_uri):
        graph = ontology_manager.graph
        c, u_c, c_unit = _get_qv(graph, mat_uri, DYN.hasWaveSpeed)
        e, u_e, e_unit = _get_qv(graph, mat_uri, DYN.hasElasticModulus)
        rho, u_rho, rho_unit = _get_qv(graph, mat_uri, DYN.hasDensity)
        assert c is not None and u_c is not None and u_c > 0
        assert e is not None and u_e is not None
        assert rho is not None and u_rho is not None

        converter = QUDTConverter(ontology_manager.qudt_manager)
        c_si = converter.to_si(c, c_unit)
        c_from_e_rho = math.sqrt(converter.to_si(e, e_unit)
                                 / converter.to_si(rho, rho_unit))

        actual_pct = u_c / abs(c) * 100
        if abs(c_si - c_from_e_rho) / c_from_e_rho <= _DERIVED_REL_TOL:
            expected_pct = 50 * math.hypot(u_e / e, u_rho / rho)
            origin = "derived sqrt(E/rho)"
        else:
            expected_pct = _LITERATURE_WAVE_SPEED_PCT
            origin = "literature"
        assert actual_pct == pytest.approx(expected_pct, abs=0.1), (
            f"{origin} wave speed: expected {expected_pct:.2f}% rel unc, "
            f"got {actual_pct:.2f}%"
        )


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
