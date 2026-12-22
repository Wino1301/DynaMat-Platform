"""SHACL tests for ``dyn:ApplicabilityRangesShape``.

The ranges a parameter card applies over (``dyn:hasApplicableStrainRange`` /
``StrainRateRange`` / ``TstarRange``) are checked on both card families.
There is no general shape for single Zerilli-Armstrong cards, so this one
targets ``dyn:ZAParameterCard`` itself.

Validates that a card with one corridor per axis, or with none, raises
nothing on these properties; that a second corridor on an axis, or a
corridor without its upper end, does; and that ensemble cards are covered.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph
from rdflib.namespace import SH

_ROOT = Path(__file__).resolve().parents[3] / "src" / "dynamat" / "ontology"
_PREFIXES = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""
_STRAIN = "dyn:hasApplicableStrainRange [ a dyn:BoundsQuantityValue ; qudt:lowerBound 2e-03 ; qudt:upperBound 4e-01 ]"
_TSTAR = "dyn:hasApplicableTstarRange [ a dyn:BoundsQuantityValue ; qudt:lowerBound 0e+00 ; qudt:upperBound 8e-02 ]"
_OPEN = "dyn:hasApplicableStrainRateRange [ a dyn:BoundsQuantityValue ; qudt:lowerBound 2e+02 ]"
_CARDS = ("JCParameterCard", "ZAParameterCard", "EnsembleParameterCard", "ZAEnsembleParameterCard")


@pytest.fixture(scope="module")
def shapes_graph():
    """The calibration and corridor shapes, with the card class hierarchy."""
    graph = Graph()
    for rel in ("shapes/jc_calibration_shapes.ttl", "shapes/qudt_shapes.ttl",
                "class_properties/jc_calibration_class.ttl",
                "class_properties/za_calibration_class.ttl"):
        graph.parse(_ROOT / rel, format="turtle")
    return graph


def _flagged(shapes_graph, card_class, *ranges):
    """Local names of the applicability properties with a result on the card."""
    from pyshacl import validate

    body = " ;\n".join((f"dyn:Card a dyn:{card_class}", *ranges))
    _, report, _ = validate(
        data_graph=Graph().parse(data=f"{_PREFIXES}{body} .", format="turtle"),
        shacl_graph=shapes_graph, ont_graph=shapes_graph, inference=None, advanced=True)
    paths = {str(path).rpartition("#")[2] for path in report.objects(None, SH.resultPath)}
    return {path for path in paths if path.startswith("hasApplic")}


@pytest.mark.parametrize("card_class", _CARDS)
def test_one_corridor_per_axis(shapes_graph, card_class):
    assert _flagged(shapes_graph, card_class) == set()
    assert _flagged(shapes_graph, card_class, _STRAIN, _TSTAR) == set()


@pytest.mark.parametrize("card_class", _CARDS)
def test_a_second_or_open_corridor_is_refused(shapes_graph, card_class):
    second = _STRAIN.replace("4e-01", "5e-01")
    assert _flagged(shapes_graph, card_class, _STRAIN, second, _OPEN) == {
        "hasApplicableStrainRange", "hasApplicableStrainRateRange"}
