"""Shape tests for src/dynamat/ontology/class_properties/material_class.ttl.

GUI form-group annotations on Material properties drive the section
layout in :class:`IndividualManagerWidget`.  Two specific invariants
are load-bearing for the catalog editor:

1. The 5 Johnson-Cook parameters (formerly under
   ``"JohnsonCookParameters"``) and ``hasWaveSpeed`` all live under
   the ``"MechanicalProperties"`` group as of 2026-05-23 — the move
   collapsed two adjacent sections into one for catalog Material
   entries.
2. ``gui:hasDisplayOrder`` values are unique within the group.  Per
   commit ``91d75e0`` (precedent: ``hasStructure`` collision with
   ``hasReinforcementMaterial``), siblings sharing a display order
   tiebreak alphabetically by URI local-name which can hide rows
   below conditional groups.  Uniqueness is therefore enforced by
   convention; this test pins it.

Validates that:
- All 5 JC params (``hasYieldStrength``, ``hasHardeningConstant``,
  ``hasHardeningExponent``, ``hasStrainRateCoefficient``,
  ``hasThermalSofteningCoefficient``) + ``hasWaveSpeed`` carry
  ``gui:hasFormGroup "MechanicalProperties"``.
- The 6 properties' ``gui:hasDisplayOrder`` values are unique.
- ``"JohnsonCookParameters"`` is no longer a form group anywhere in
  the file — regression guard for the rename — nor in the shapes.
- ``hasHardeningConstant`` is labelled for both of its uses: ``K`` of the
  power law on a material, Johnson-Cook ``B`` on a card.
- ``dyn:PowerLawHardening`` is a ``dyn:ConstitutiveModel`` and names the
  three material properties it reads.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef

DYN = Namespace("https://dynamat.utep.edu/ontology#")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")

MECH_GROUP_PROPERTIES = [
    "hasWaveSpeed",
    "hasYieldStrength",
    "hasHardeningConstant",
    "hasHardeningExponent",
    "hasStrainRateCoefficient",
    "hasThermalSofteningCoefficient",
]


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def material_class_graph():
    """Parse material_class.ttl once per module — pure rdflib, no OntologyManager."""
    path = (
        Path(__file__).resolve().parents[3]
        / "src" / "dynamat" / "ontology" / "class_properties"
        / "material_class.ttl"
    )
    g = Graph()
    g.parse(str(path), format="turtle")
    return g


# ============================================================================
# MechanicalProperties group membership
# ============================================================================

class TestMechanicalPropertiesGroup:
    """All 6 properties land under the MechanicalProperties form group."""

    @pytest.mark.parametrize("local_name", MECH_GROUP_PROPERTIES)
    def test_property_in_mechanical_properties_group(
        self, material_class_graph, local_name
    ):
        group = material_class_graph.value(
            DYN[local_name], GUI.hasFormGroup
        )
        assert group is not None, f"{local_name} has no gui:hasFormGroup"
        assert str(group) == "MechanicalProperties"


# ============================================================================
# Display-order uniqueness
# ============================================================================

class TestDisplayOrderUniqueness:
    """Within MechanicalProperties, every property gets a unique order."""

    def test_orders_are_unique(self, material_class_graph):
        orders = []
        for name in MECH_GROUP_PROPERTIES:
            o = material_class_graph.value(DYN[name], GUI.hasDisplayOrder)
            assert o is not None, f"{name} has no gui:hasDisplayOrder"
            orders.append((name, int(o)))

        seen: dict[int, str] = {}
        for name, order in orders:
            assert order not in seen, (
                f"Display-order collision in MechanicalProperties: "
                f"{name} and {seen[order]} both at order {order}"
            )
            seen[order] = name

    def test_orders_cover_one_through_six(self, material_class_graph):
        # Not strictly required (could be sparse), but the current
        # layout uses 1..6 contiguously and this test pins it so any
        # later renumbering is deliberate.
        orders = {
            int(material_class_graph.value(DYN[n], GUI.hasDisplayOrder))
            for n in MECH_GROUP_PROPERTIES
        }
        assert orders == {1, 2, 3, 4, 5, 6}


# ============================================================================
# JohnsonCookParameters rename regression guard
# ============================================================================

class TestJohnsonCookGroupRetired:
    """The old form group name must not reappear anywhere in the file."""

    def test_no_property_uses_johnson_cook_parameters_group(
        self, material_class_graph
    ):
        offenders = list(
            material_class_graph.subjects(
                GUI.hasFormGroup, Literal("JohnsonCookParameters")
            )
        )
        assert offenders == [], (
            f"Found {len(offenders)} property(ies) still tagged with the "
            f"retired 'JohnsonCookParameters' form group: {offenders}"
        )


# ============================================================================
# Power-law hardening
# ============================================================================

_ONTOLOGY = Path(__file__).resolve().parents[3] / "src" / "dynamat" / "ontology"


class TestPowerLawHardening:
    """One hardening constant for the power law and Johnson-Cook."""

    def test_hardening_constant_names_both_uses(self, material_class_graph):
        name = str(material_class_graph.value(
            DYN.hasHardeningConstant, GUI.hasDisplayName))
        assert "K" in name and "JC: B" in name

    def test_model_individual_names_its_properties(self):
        g = Graph().parse(
            _ONTOLOGY / "class_individuals" / "constitutive_model_individuals.ttl")
        assert (DYN.PowerLawHardening, RDF.type, DYN.ConstitutiveModel) in g
        comment = str(g.value(DYN.PowerLawHardening, RDFS.comment))
        for prop in ("hasYieldStrength", "hasHardeningConstant", "hasHardeningExponent"):
            assert f"dyn:{prop}" in comment

    def test_shapes_do_not_use_the_retired_group(self):
        text = (_ONTOLOGY / "shapes" / "material_shapes.ttl").read_text(encoding="utf-8")
        assert "JohnsonCookParameters" not in text
