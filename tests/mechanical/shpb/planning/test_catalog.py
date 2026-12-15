"""Tests for dynamat.mechanical.shpb.planning.catalog.

Values are stored in each property's unit (MPa, g/cm³, mm, °C); the solver
takes SI.
"""

from __future__ import annotations

from dataclasses import astuple
from types import SimpleNamespace

import pytest
from rdflib import Graph

from dynamat.mechanical.shpb.planning import (
    MissingCatalogValue, card_law, material_of, power_law, power_laws, read_bar,
    read_material, read_yield_strength,
)

STEEL = "https://dynamat.utep.edu/ontology#PT_Steel"
REFERENCED = "https://dynamat.utep.edu/ontology#PT_Referenced"


def _value(value: float, unit: str, source: str, citation: str = "", role: str = "") -> str:
    cited = f' ; dc:bibliographicCitation "{citation}"' if citation else ""
    typed = f", dyn:{role}Value" if role else ""
    return (f'[ a qudt:QuantityValue{typed} ; dc:source "{source}"{cited} ; '
            f'qudt:numericValue "{value}"^^xsd:double ; qudt:unit unit:{unit} ]')


@pytest.fixture
def referenced(planner_catalog):
    """Add ``dyn:PT_Referenced`` with the given values; remove it after."""
    added = Graph()

    def add(*values: tuple[str, str]) -> str:
        body = " ;\n    ".join(f"dyn:{prop} {value}" for prop, value in values)
        added.parse(data=(
            "@prefix dc: <http://purl.org/dc/terms/> .\n"
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
            "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            f"dyn:PT_Referenced a dyn:Material ;\n    {body} .\n"), format="turtle")
        for triple in added:
            planner_catalog.graph.add(triple)
        return REFERENCED

    yield add
    for triple in added:
        planner_catalog.graph.remove(triple)


class TestBar:
    def test_si_units(self, planner_catalog):
        bar = read_bar(planner_catalog, "dyn:PT_IncidentBar")
        assert bar.wave_speed == pytest.approx(5000.0)
        assert bar.elastic_modulus == pytest.approx(200e9)
        assert bar.area == pytest.approx(71.25e-6)
        assert bar.density == pytest.approx(8000.0)

    def test_material(self, planner_catalog):
        assert material_of(planner_catalog, "dyn:PT_IncidentBar") == STEEL

    def test_missing_values_are_named(self, planner_catalog):
        with pytest.raises(MissingCatalogValue) as caught:
            read_bar(planner_catalog, "dyn:PT_StrikerOther")
        assert caught.value.properties == ("hasWaveSpeed", "hasElasticModulus", "hasDensity")
        assert "PT_OtherSteel" in caught.value.uri

    def test_bar_without_a_material(self, planner_catalog):
        with pytest.raises(MissingCatalogValue, match="hasMaterial"):
            material_of(planner_catalog, "dyn:PT_StrikerBare")

    def test_yield_strength_is_optional(self, planner_catalog):
        assert read_yield_strength(planner_catalog, STEEL) == pytest.approx(415e6)
        assert read_yield_strength(planner_catalog, "dyn:PT_Sample") is None


class TestMaterial:
    def test_units(self, planner_catalog):
        material = read_material(planner_catalog, "dyn:PT_Sample")
        assert material.melting_point == pytest.approx(1648.15)     # from 1375 °C
        assert material.elastic_modulus == pytest.approx(193000.0)  # MPa
        assert material.specific_heat == pytest.approx(500.0)
        assert material.beta == 0.9

    def test_missing_thermal_values_are_named(self, planner_catalog):
        with pytest.raises(MissingCatalogValue, match="hasSpecificHeat, hasMeltingPoint"):
            read_material(planner_catalog, STEEL)


    def test_without_heating_no_thermal_value_is_needed(self, planner_catalog):
        material = read_material(planner_catalog, "dyn:PT_NoCard", heating=False)
        assert material.elastic_modulus == pytest.approx(70000.0)


class TestPowerLaw:
    def test_reads_the_three_values(self, planner_catalog):
        law = power_law(planner_catalog, "dyn:PT_NoCard")
        assert astuple(law) == pytest.approx((300.0, 1000.0, 0.5))

    def test_names_what_is_missing(self, planner_catalog):
        """A yield strength alone is what six catalog materials have today."""
        with pytest.raises(MissingCatalogValue) as caught:
            power_law(planner_catalog, STEEL)
        assert caught.value.properties == ("hasHardeningConstant", "hasHardeningExponent")

    def test_one_law_per_reference(self, planner_catalog, referenced):
        """A lab's K and n beside a paper's set: two laws, never a mix."""
        uri = referenced(
            ("hasYieldStrength", _value(300.0, "MegaPA", "Literature", "Paper (2001)")),
            ("hasHardeningConstant", _value(1000.0, "MegaPA", "Literature", "Paper (2001)")),
            ("hasHardeningExponent", _value(0.5, "UNITLESS", "Literature", "Paper (2001)")),
            ("hasHardeningConstant", _value(1.2, "GigaPA", "Experimental", "Lab fit")),
            ("hasHardeningExponent", _value(0.3, "UNITLESS", "Experimental", "Lab fit")),
        )
        lab, paper = power_laws(planner_catalog, uri)     # the better source first
        assert (lab.reference, lab.yield_reference) == ("Lab fit", "Paper (2001)")
        assert astuple(lab.law) == pytest.approx((300.0, 1200.0, 0.3))
        assert (paper.reference, paper.yield_reference) == ("Paper (2001)", None)
        assert astuple(paper.law) == pytest.approx((300.0, 1000.0, 0.5))
        assert power_law(planner_catalog, uri) == lab.law
        assert power_law(planner_catalog, uri, "Paper (2001)") == paper.law
        with pytest.raises(ValueError, match="no power law of Other"):
            power_law(planner_catalog, uri, "Other")

    def test_the_role_ranks_before_the_source(self, planner_catalog, referenced):
        """A fitted (Determined) K before a Specified one of a better source,
        as ``get_property_value`` reads it."""
        uri = referenced(
            ("hasYieldStrength", _value(300.0, "MegaPA", "Literature", "Paper", "Measured")),
            ("hasHardeningConstant", _value(900.0, "MegaPA", "User", "Deck", "Specified")),
            ("hasHardeningExponent", _value(0.4, "UNITLESS", "User", "Deck", "Determined")),
            ("hasHardeningConstant", _value(1000.0, "MegaPA", "Literature", "Paper", "Determined")),
            ("hasHardeningExponent", _value(0.5, "UNITLESS", "Literature", "Paper", "Determined")),
        )
        assert [law.reference for law in power_laws(planner_catalog, uri)] == ["Paper", "Deck"]
        read = planner_catalog.shpb_queries.get_property_value(uri, "dyn:hasHardeningConstant")
        assert read == pytest.approx(1000.0)

    def test_a_note_after_a_semicolon_is_not_the_reference(self, planner_catalog, referenced):
        uri = referenced(
            ("hasYieldStrength", _value(280.0, "MegaPA", "Literature", "Web search")),
            ("hasHardeningConstant", _value(185.0, "MegaPA", "Literature", "CDA; range 170-200")),
            ("hasHardeningExponent", _value(0.335, "UNITLESS", "Literature",
                                            "CDA; range 0.30-0.37")),
        )
        law, = power_laws(planner_catalog, uri)
        assert (law.reference, law.yield_reference) == ("CDA", "Web search")

    def test_k_and_n_of_different_references_are_refused(self, planner_catalog, referenced):
        uri = referenced(
            ("hasYieldStrength", _value(280.0, "MegaPA", "Literature")),
            ("hasHardeningConstant", _value(185.0, "MegaPA", "Literature", "Paper A")),
            ("hasHardeningExponent", _value(0.3, "UNITLESS", "Literature", "Paper B")),
        )
        with pytest.raises(ValueError, match="different references"):
            power_laws(planner_catalog, uri)


class TestCardLaw:
    """A run is anything with the summary's fields."""

    JC = {"A": 300.0, "B": 1000.0, "n": 0.6, "C": 0.05, "m": 1.0}

    def _run(self, **changes):
        return SimpleNamespace(**{
            "run_name": "R1", "model_key": "johnson_cook", "jc_params": self.JC,
            "reference_strain_rate": 1700.0, **changes})

    @pytest.fixture
    def material(self, planner_catalog):
        return read_material(planner_catalog, "dyn:PT_Sample")

    def test_reads_the_card_at_its_reference_rate(self, material):
        law = card_law(self._run(), material)
        assert law.at_point(0.1, 1700.0, 0.0) == pytest.approx(300.0 + 1000.0 * 0.1 ** 0.6)
        assert law.ctx.T_melt == pytest.approx(1648.15)

    def test_refuses_a_card_without_a_reference_rate(self, material):
        with pytest.raises(ValueError, match="R1 has no reference strain rate"):
            card_law(self._run(reference_strain_rate=None), material)

    def test_refuses_a_card_without_a_parameter(self, material):
        short = {k: v for k, v in self.JC.items() if k != "n"}
        with pytest.raises(ValueError):
            card_law(self._run(jc_params=short), material)
