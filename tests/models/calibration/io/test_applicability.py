"""Tests for dynamat.models.calibration.io.applicability.

``applicability_conditions`` is the one producer of a card's
``applicability`` payload; the fit writer, the PINN ensemble runner and the
calibration wizard all call it.

Validates that:
- each range names its own property, so strain and T* (both dimensionless)
  can be told apart;
- a missing range, or no dataset at all, gives no condition;
- the quantity kinds and units are the ones the ontology declares for the
  properties.  The save gate does not check this (the generated unit shapes
  accept any corridor node), so this test does.
"""

from __future__ import annotations

from types import SimpleNamespace

from rdflib import RDFS

from dynamat.models.calibration.io.applicability import _RANGES, applicability_conditions

_DATASET = SimpleNamespace(
    strain_range=(0.002, 0.41), strain_rate_range=(218.0, 4743.0), T_star_range=(0.0, 0.08))


def test_each_range_names_its_property():
    assert {c["property"]: (c["lower"], c["upper"]) for c in applicability_conditions(_DATASET)} == {
        "dyn:hasApplicableStrainRange": (0.002, 0.41),
        "dyn:hasApplicableStrainRateRange": (218.0, 4743.0),
        "dyn:hasApplicableTstarRange": (0.0, 0.08),
    }


def test_a_missing_range_gives_no_condition():
    (condition,) = applicability_conditions(SimpleNamespace(strain_range=(0.0, 0.5)))
    assert condition == {
        "property": "dyn:hasApplicableStrainRange", "quantity_kind": "qkdv:DimensionlessRatio",
        "lower": 0.0, "upper": 0.5, "unit": "unit:UNITLESS",
    }
    assert applicability_conditions(SimpleNamespace()) == []
    assert applicability_conditions(None) == []


def test_kinds_and_units_are_the_declared_ones(ontology_manager):
    ns, graph = ontology_manager.namespace_manager, ontology_manager.graph
    for _attribute, prop, quantity_kind, unit in _RANGES:
        ref = ns.resolve_prefixed_uri(prop)
        assert graph.value(ref, ns.QUDT.hasQuantityKind) == ns.resolve_prefixed_uri(quantity_kind)
        assert str(graph.value(ref, ns.DYN.hasUnit)) == unit
        assert (ref, RDFS.subPropertyOf, ns.DYN.hasApplicabilityCondition) in graph
