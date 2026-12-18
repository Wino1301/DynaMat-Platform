"""
Pinned outcomes of the shipped ``gui:Constraint`` form rules, as data.

Role
----
The parity baseline between the Qt form path and the Qt-free rule
evaluator behind the save gate.  Each
:class:`~rule_scenario_spec.Scenario` names a form class, replays user
actions, and pins the settled outcome (visibility, calculated values
with unit and uncertainty, populated values and read-only state,
generated IDs, filtered dropdown options).  The outcomes are the
behaviour the user decided on 2026-10-09 (notes cite the decision,
``D1`` .. ``D8``); a scenario whose outcome is pinned but still open for
discussion carries a ``note`` with ``FINDING``.

Also holds the synthetic catalog the scenarios run against
(:data:`SYNTHETIC_INDIVIDUALS_TTL`, loaded as the isolated data tree's
user individuals) and the seeded specimen folders that make the
generated sequence numbers deterministic
(:data:`SEEDED_SPECIMEN_FOLDERS`).

Ontology Terms
--------------
- ``gui:specimen_c001`` .. ``gui:specimen_c022`` -- ``dyn:Specimen``.
- ``gui:design_c001`` .. ``gui:design_c006`` -- ``dyn:LatticeDesign``.
- ``gui:instance_c001`` .. ``gui:instance_c015`` -- ``dyn:SpecimenModel``
  and its subclasses ``dyn:LatticeManufacturingInstance`` /
  ``dyn:ModelInstance``.
- ``gui:shpb_c001`` .. ``gui:shpb_c003``, ``gui:shpb_calc_001`` ..
  ``gui:shpb_calc_005`` -- ``dyn:SHPBCompression``.
- ``gui:specimen_batch_c001`` .. ``gui:specimen_batch_c006`` (no
  ``c004``, removed 2026-10-09) -- ``dyn:SpecimenBatchID``.
- ``gui:calibration_c001`` / ``gui:calibration_c002`` --
  ``dyn:PINNHyperparameterConfig``.
- ``gui:bar_c001`` -- ``dyn:Bar``.
- ``dyn:Material``, ``dyn:Composite``, ``dyn:StrikerBar``,
  ``dyn:IncidentBar``, ``dyn:PulseShaperDisc``, ``dyn:SpecimenBatchID``,
  ``dyn:PhaseDescription`` -- synthetic catalog individuals (``dyn:Scn*``).

Related Modules
---------------
- ``rule_scenario_spec`` -- the scenario / outcome shapes and the
  action constructors used below.
- ``test_form_rule_scenarios`` -- runs every scenario through every
  registered driver, plus the coverage guard.
- :mod:`dynamat.gui.dependencies.generation_engine` -- its specimen-root
  scan reads :data:`SEEDED_SPECIMEN_FOLDERS`.

Notes
-----
Synthetic catalog values (chosen so every expected number is checkable
by hand):

- ``dyn:ScnAlloy`` (code ``SCNA``): wave speed 5000 m/s, density
  8 g/cm3, modulus 200000 MPa.  ``dyn:ScnComposite`` (``SCNC``) is a
  ``dyn:Composite``.
- Strikers 300 mm and 450 mm, incident bar 2400 mm, all ``ScnAlloy``.
  Velocity 10 m/s gives T = 2L/C = 0.12 ms, pulse length 2L = 600 mm,
  strain V/(2C) = 0.001, stress rho*C*V/2 = 200 MPa.
- Specimen folders ``DYNML-SCNA-0007`` (open root) and
  ``DYNML-SCNA-0012`` (restricted root): the next ``SCNA`` ID is
  ``DYNML-SCNA-0013`` (max over the union + 1); ``SCNC`` has none, so
  ``DYNML-SCNC-0001``.
"""

from __future__ import annotations

from rule_scenario_spec import TODAY, Scenario, clear, load, set_

# ============================================================================
# Synthetic catalog + seeded data tree
# ============================================================================

SYNTHETIC_INDIVIDUALS_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .

dyn:ScnAlloy a owl:NamedIndividual, dyn:Material ;
    rdfs:label "Scenario Alloy" ;
    dyn:hasMaterialName "Scenario Alloy" ;
    dyn:hasMaterialCode "SCNA" ;
    dyn:hasWaveSpeed [ a qudt:QuantityValue ; qudt:numericValue "5000.0"^^xsd:double ; qudt:unit unit:M-PER-SEC ] ;
    dyn:hasDensity [ a qudt:QuantityValue ; qudt:numericValue "8.0"^^xsd:double ; qudt:unit unit:GM-PER-CentiM3 ] ;
    dyn:hasElasticModulus [ a qudt:QuantityValue ; qudt:numericValue "200000.0"^^xsd:double ; qudt:unit unit:MegaPA ] .

dyn:ScnComposite a owl:NamedIndividual, dyn:Composite ;
    rdfs:label "Scenario Composite" ;
    dyn:hasMaterialName "Scenario Composite" ;
    dyn:hasMaterialCode "SCNC" .

dyn:ScnStriker300 a owl:NamedIndividual, dyn:StrikerBar ;
    rdfs:label "Scenario Striker 300 mm" ;
    dyn:hasMaterial dyn:ScnAlloy ;
    dyn:hasOriginalLength [ a qudt:QuantityValue ; qudt:numericValue "300.0"^^xsd:double ; qudt:unit unit:MilliM ] .

dyn:ScnStriker450 a owl:NamedIndividual, dyn:StrikerBar ;
    rdfs:label "Scenario Striker 450 mm" ;
    dyn:hasMaterial dyn:ScnAlloy ;
    dyn:hasOriginalLength [ a qudt:QuantityValue ; qudt:numericValue "450.0"^^xsd:double ; qudt:unit unit:MilliM ] .

dyn:ScnIncident a owl:NamedIndividual, dyn:IncidentBar ;
    rdfs:label "Scenario Incident Bar" ;
    dyn:hasMaterial dyn:ScnAlloy ;
    dyn:hasOriginalLength [ a qudt:QuantityValue ; qudt:numericValue "2400.0"^^xsd:double ; qudt:unit unit:MilliM ] .

dyn:ScnShaper a owl:NamedIndividual, dyn:PulseShaperDisc ;
    rdfs:label "Scenario Pulse Shaper" ;
    dyn:hasMaterial dyn:ScnAlloy .

dyn:ScnBatch_AM a owl:NamedIndividual, dyn:SpecimenBatchID ;
    rdfs:label "SCN-BATCH-AM" ;
    dyn:hasMaterial dyn:ScnComposite ;
    dyn:hasManufacturingMethod dyn:3DPrinting ;
    dyn:hasManufacturedDate "2026-01-15"^^xsd:date ;
    dyn:hasBuildOrientation dyn:CustomOrientation ;
    dyn:hasLayerThickness [ a qudt:QuantityValue ; qudt:numericValue "30.0"^^xsd:double ; qudt:unit unit:MicroM ] .

dyn:ScnPhases a owl:NamedIndividual, dyn:PhaseDescription ;
    rdfs:label "Scenario Phases" ;
    dyn:hasPhase1Material dyn:ScnAlloy ;
    dyn:hasPhase2Material dyn:ScnComposite ;
    dyn:hasPhase1VolumeFraction "0.7"^^xsd:double ;
    dyn:hasPhase2VolumeFraction "0.3"^^xsd:double .

dyn:ScnLMI a owl:NamedIndividual, dyn:LatticeManufacturingInstance ;
    rdfs:label "Scenario LMI" .

dyn:ScnPorosity a owl:NamedIndividual, dyn:ObservedPorosityMeasurement ;
    rdfs:label "Scenario Porosity" .
"""

# (root attribute on Config, folder name).  Read by the generation
# engine's specimen-root scan; nothing is ever written there.
SEEDED_SPECIMEN_FOLDERS: tuple[tuple[str, str], ...] = (
    ("SPECIMENS_DIR", "DYNML-SCNA-0007"),
    ("RESTRICTED_SPECIMENS_DIR", "DYNML-SCNA-0012"),
)

# ============================================================================
# Rules no scenario can reach, with the reason
# ============================================================================

UNREACHABLE_RULES: dict[str, str] = {
    # Empty since 2026-10-13, when its only entry, gui:export_c001 (trigger
    # dyn:isValidityOverridden, targets no longer in the ontology), was
    # removed from gui_shpb_rules.ttl.  A rule added here must name why no
    # form can reach it; test_unreachable_rules_stay_unreachable then pins
    # that its triggers stay off its form.
}

# ============================================================================
# Field groups (Specimen form)
# ============================================================================

_PHASE_FIELDS = [
    "dyn:hasPhaseDescription",
    "dyn:hasPhase1Material", "dyn:hasPhase2Material",
    "dyn:hasPhase1VolumeFraction", "dyn:hasPhase2VolumeFraction",
]
_PHASE_TARGETS = _PHASE_FIELDS[1:]
_CYLINDER_VISIBLE = [
    "dyn:hasOriginalDiameter", "dyn:hasOriginalHeight", "dyn:hasOriginalCrossSection",
    "dyn:hasOriginalMass",
    "dyn:hasFinalDiameter", "dyn:hasFinalHeight", "dyn:hasFinalCrossSection",
    "dyn:hasFinalMass",
]
_CUBE_VISIBLE = [
    "dyn:hasOriginalLength", "dyn:hasOriginalCrossSection", "dyn:hasOriginalMass",
    "dyn:hasFinalLength", "dyn:hasFinalCrossSection", "dyn:hasFinalMass",
]
_DOGBONE_VISIBLE = [
    "dyn:hasOriginalLength", "dyn:hasOriginalGaugeLength", "dyn:hasOriginalWidth",
    "dyn:hasOriginalThickness", "dyn:hasOriginalCrossSection", "dyn:hasOriginalMass",
    "dyn:hasFinalLength", "dyn:hasFinalGaugeLength", "dyn:hasFinalWidth",
    "dyn:hasFinalThickness", "dyn:hasFinalCrossSection", "dyn:hasFinalMass",
]
_AM_FIELDS = ["dyn:hasBuildOrientation", "dyn:hasLayerThickness"]
_CAST_FIELDS = [
    "dyn:hasMoltenMetalTemperature", "dyn:hasMoldTemperature", "dyn:hasCastCoolingDuration",
]
_HT_FIELDS = [
    "dyn:hasHeatTreatmentTemperature", "dyn:hasHeatTreatmentDuration",
    "dyn:hasCoolingTime", "dyn:hasCoolingRate",
]
# The nine gui:specimen_c002 population targets, all locked while a batch is set.
_BATCH_TARGETS = [
    "dyn:hasMaterial", "dyn:hasManufacturingMethod", "dyn:hasManufacturedDate",
    "dyn:hasBuildOrientation", "dyn:hasLayerThickness", "dyn:hasMachiningTolerance",
    "dyn:hasMoltenMetalTemperature", "dyn:hasMoldTemperature", "dyn:hasCastCoolingDuration",
]
_ALL_STRUCTURES = [None, "dyn:LatticeStructure", "dyn:MonolithicMaterial"]
_COMPOSITE_STRUCTURES = [None, "dyn:LatticeStructure"]
# A specimen-ID widget nothing was generated into.
_NO_ID = ""
_NEXT_SCNA_ID = "DYNML-SCNA-0013"
_NEXT_SCNC_ID = "DYNML-SCNC-0001"


def _area(value: float, unit: str, uncertainty: float | None = None) -> dict:
    """Expected calculated quantity: value + unit (+ uncertainty)."""
    return {"value": value, "unit": unit, "uncertainty": uncertainty}


_EMPTY_AREA = {"value": 0.0, "unit": "unit:MilliM2", "uncertainty": None, "source": None}

# ============================================================================
# dyn:Specimen
# ============================================================================

_SPECIMEN: list[Scenario] = [
    {
        "id": "specimen_fresh_form",
        "form": "dyn:Specimen",
        "covers": [
            "gui:specimen_c001", "gui:specimen_c004", "gui:specimen_c011", "gui:specimen_c012",
            "gui:specimen_c013", "gui:specimen_c014", "gui:specimen_c015", "gui:specimen_c016",
            "gui:specimen_c017", "gui:specimen_c019", "gui:specimen_c021", "gui:specimen_c022",
        ],
        "actions": [],
        "expected": {
            "visible_only": [],
            "values": {"dyn:hasSpecimenID": _NO_ID, "dyn:hasMaterial": None},
            "options": {"dyn:hasStructure": _ALL_STRUCTURES},
            "editable": _BATCH_TARGETS,
        },
        "note": (
            "D8 (2026-10-09): the placeholder is not a value, so the gui:anyValue "
            "shortcut does not fire c001 on the unselected material and no "
            "'DYNML-(Select...)-0001' ID is generated. c011's literal "
            "gui:whenValue \"(Select...)\" still matches and hides every dimension."
        ),
    },
    {
        "id": "specimen_material_generates_id",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c001", "gui:specimen_c004", "gui:specimen_c021"],
        "actions": [set_("dyn:hasMaterial", "dyn:ScnAlloy")],
        "expected": {
            "visible_only": [],
            "values": {"dyn:hasSpecimenID": _NEXT_SCNA_ID},
            "options": {"dyn:hasStructure": _ALL_STRUCTURES},
        },
        "note": "Sequence = max over BOTH specimen roots (0007 open, 0012 restricted) + 1.",
    },
    {
        "id": "specimen_composite_material",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c001", "gui:specimen_c004", "gui:specimen_c021"],
        "actions": [set_("dyn:hasMaterial", "dyn:ScnComposite")],
        "expected": {
            "visible_only": _PHASE_FIELDS,
            "values": {"dyn:hasSpecimenID": _NEXT_SCNC_ID},
            "options": {"dyn:hasStructure": _COMPOSITE_STRUCTURES},
        },
    },
    {
        "id": "specimen_composite_then_alloy",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c001", "gui:specimen_c004", "gui:specimen_c021"],
        "actions": [
            set_("dyn:hasMaterial", "dyn:ScnComposite"),
            set_("dyn:hasMaterial", "dyn:ScnAlloy"),
        ],
        "expected": {
            "visible_only": [],
            "values": {"dyn:hasSpecimenID": _NEXT_SCNA_ID},
            "options": {"dyn:hasStructure": _ALL_STRUCTURES},
        },
        "note": "Filter inverse restores Monolithic; ID regenerates for the new material.",
    },
    {
        "id": "specimen_composite_drops_selected_monolithic",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c021", "gui:specimen_c022"],
        "actions": [
            set_("dyn:hasStructure", "dyn:MonolithicMaterial"),
            set_("dyn:hasMaterial", "dyn:ScnComposite"),
        ],
        "expected": {
            "visible_only": _PHASE_FIELDS,
            "values": {"dyn:hasStructure": None},
            "options": {"dyn:hasStructure": _COMPOSITE_STRUCTURES},
        },
        "note": "Cascade filter -> hasStructure -> visibility: the excluded selection falls to the placeholder.",
    },
    {
        "id": "specimen_composite_keeps_selected_lattice",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c021", "gui:specimen_c022"],
        "actions": [
            set_("dyn:hasStructure", "dyn:LatticeStructure"),
            set_("dyn:hasMaterial", "dyn:ScnComposite"),
        ],
        "expected": {
            "visible_only": _PHASE_FIELDS + ["dyn:hasLatticeType"],
            "values": {"dyn:hasStructure": "dyn:LatticeStructure"},
            "options": {"dyn:hasStructure": _COMPOSITE_STRUCTURES},
        },
        "reorderings": [[1, 0]],
        "note": "Cascade filter -> hasStructure -> visibility: a surviving selection is restored and lattice type stays shown.",
    },
    {
        "id": "specimen_lattice_structure",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c022"],
        "actions": [set_("dyn:hasStructure", "dyn:LatticeStructure")],
        "expected": {"visible_only": ["dyn:hasLatticeType"]},
    },
    {
        "id": "specimen_lattice_then_monolithic",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c022"],
        "actions": [
            set_("dyn:hasStructure", "dyn:LatticeStructure"),
            set_("dyn:hasStructure", "dyn:MonolithicMaterial"),
        ],
        "expected": {"visible_only": []},
    },
    {
        "id": "specimen_cylinder",
        "form": "dyn:Specimen",
        "covers": [
            "gui:specimen_c005", "gui:specimen_c006", "gui:specimen_c007", "gui:specimen_c008",
            "gui:specimen_c011",
        ],
        "actions": [
            set_("dyn:hasShape", "dyn:CylindricalShape"),
            set_("dyn:hasOriginalDiameter", {"value": 10.0, "uncertainty": 0.1}),
            set_("dyn:hasFinalDiameter", {"value": 0.5, "unit": "unit:IN", "uncertainty": 0.01}),
        ],
        "expected": {
            "visible_only": _CYLINDER_VISIBLE,
            "values": {
                "dyn:hasOriginalCrossSection": _area(78.539816, "unit:MilliM2", 1.570796),
                "dyn:hasFinalCrossSection": _area(0.196350, "unit:IN2", 0.00785398),
            },
        },
        "reorderings": [[0, 2, 1]],
        "note": "A = pi (d/2)^2, dA = pi (d/2) dd; an inch input yields IN2 (kind-gated composition).",
    },
    {
        "id": "specimen_cylinder_diameter_cleared",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c005"],
        "actions": [
            set_("dyn:hasShape", "dyn:CylindricalShape"),
            set_("dyn:hasOriginalDiameter", {"value": 10.0, "uncertainty": 0.1}),
            clear("dyn:hasOriginalDiameter"),
        ],
        "expected": {
            "visible_only": _CYLINDER_VISIBLE,
            "values": {"dyn:hasOriginalCrossSection": _EMPTY_AREA},
        },
        "note": (
            "D1: the target is tied to its inputs; a 0.0 diameter is not filled, so the "
            "area is cleared (value, uncertainty and Computed mark dropped, unit kept). The "
            "c005 condition still holds at 0.0 (value_matches counts 0.0 as gui:anyValue); "
            "its inputs do not resolve."
        ),
    },
    {
        "id": "specimen_shape_cleared_then_cylinder_recomputes",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c005", "gui:specimen_c011"],
        "actions": [
            set_("dyn:hasShape", "dyn:CylindricalShape"),
            set_("dyn:hasOriginalDiameter", 10.0),
            clear("dyn:hasShape"),
            set_("dyn:hasShape", "dyn:CylindricalShape"),
        ],
        "expected": {
            "visible_only": _CYLINDER_VISIBLE,
            "values": {
                "dyn:hasOriginalDiameter": 10.0,
                "dyn:hasOriginalCrossSection": {
                    "value": 78.539816, "unit": "unit:MilliM2", "source": "Computed",
                },
            },
        },
        "note": (
            "D1/D3: the area was cleared while hidden (no shape); showing it again with "
            "its input filled recomputes it. The diameter kept its typed value while hidden."
        ),
    },
    {
        "id": "specimen_cube",
        "form": "dyn:Specimen",
        "covers": [
            "gui:specimen_c005", "gui:specimen_c006", "gui:specimen_c007", "gui:specimen_c008",
            "gui:specimen_c011",
        ],
        "actions": [
            set_("dyn:hasShape", "dyn:CubicShape"),
            set_("dyn:hasOriginalLength", 10.0),
            set_("dyn:hasFinalLength", {"value": 9.5, "uncertainty": 0.05}),
        ],
        "expected": {
            "visible_only": _CUBE_VISIBLE,
            "values": {
                "dyn:hasOriginalCrossSection": _area(100.0, "unit:MilliM2"),
                "dyn:hasFinalCrossSection": _area(90.25, "unit:MilliM2", 0.95),
            },
        },
        "reorderings": [[0, 2, 1]],
    },
    {
        "id": "specimen_cylinder_then_cube",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c005", "gui:specimen_c007", "gui:specimen_c011"],
        "actions": [
            set_("dyn:hasShape", "dyn:CylindricalShape"),
            set_("dyn:hasOriginalDiameter", 10.0),
            set_("dyn:hasShape", "dyn:CubicShape"),
        ],
        "expected": {
            "visible_only": _CUBE_VISIBLE,
            "values": {
                "dyn:hasOriginalCrossSection": _EMPTY_AREA,
                "dyn:hasOriginalDiameter": 10.0,
            },
        },
        "note": (
            "History independence: matches a direct cube pick (c007 recalculates with no "
            "length and clears the cylinder's area). The hidden diameter keeps 10.0."
        ),
    },
    {
        "id": "specimen_dogbone",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c009", "gui:specimen_c010", "gui:specimen_c011"],
        "actions": [
            set_("dyn:hasShape", "dyn:DogboneShape"),
            set_("dyn:hasOriginalWidth", 5.0),
            set_("dyn:hasOriginalThickness", 2.0),
            set_("dyn:hasFinalWidth", {"value": 0.2, "unit": "unit:IN"}),
            set_("dyn:hasFinalThickness", 2.0),
        ],
        "expected": {
            "visible_only": _DOGBONE_VISIBLE,
            "values": {
                "dyn:hasOriginalCrossSection": _area(10.0, "unit:MilliM2"),
                "dyn:hasFinalCrossSection": _area(1.016e-5, "unit:M2"),
            },
        },
        "reorderings": [[0, 2, 1, 4, 3], [0, 4, 3, 2, 1]],
        "note": "Mixed input units (in x mm) give the SI area unit (unit:M2).",
    },
    {
        "id": "specimen_dogbone_si_uncertainty_keeps_six_figures",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c010"],
        "actions": [
            set_("dyn:hasShape", "dyn:DogboneShape"),
            set_("dyn:hasFinalWidth", {"value": 0.2, "unit": "unit:IN", "uncertainty": 0.001}),
            set_("dyn:hasFinalThickness", {"value": 2.0, "uncertainty": 0.01}),
        ],
        "expected": {
            "values": {"dyn:hasFinalCrossSection": _area(1.016e-5, "unit:M2", 7.18420e-8)},
        },
        "note": (
            "E2 (2026-10-12): mixed input units move the result to unit:M2; the "
            "uncertainty spinbox now keeps 6 significant figures at any magnitude, so the "
            "propagated 7.18420e-8 m^2 (sqrt(2) x 0.0508 mm^2) is kept instead of rounding to 0."
        ),
    },
    {
        "id": "specimen_dogbone_partial_inputs",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c009"],
        "actions": [
            set_("dyn:hasShape", "dyn:DogboneShape"),
            set_("dyn:hasOriginalWidth", 5.0),
        ],
        "expected": {
            "visible_only": _DOGBONE_VISIBLE,
            "values": {"dyn:hasOriginalCrossSection": _EMPTY_AREA},
        },
    },
    {
        "id": "specimen_shape_back_to_placeholder",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c005", "gui:specimen_c011"],
        "actions": [
            set_("dyn:hasShape", "dyn:CylindricalShape"),
            set_("dyn:hasOriginalDiameter", 10.0),
            clear("dyn:hasShape"),
        ],
        "expected": {
            "visible_only": [],
            "values": {"dyn:hasOriginalCrossSection": _EMPTY_AREA},
        },
        "note": (
            "D3 (finding 3 resolved): c011 hides every dimension, and a hidden calculated "
            "target is cleared, so no stale 78.54 mm^2 marked Computed is left behind."
        ),
    },
    {
        "id": "specimen_machining",
        "form": "dyn:Specimen",
        "covers": [
            "gui:specimen_c012", "gui:specimen_c013", "gui:specimen_c015", "gui:specimen_c016",
        ],
        "actions": [set_("dyn:hasManufacturingMethod", ["dyn:Machining"])],
        "expected": {
            "visible_only": ["dyn:hasManufacturedDate", "dyn:hasMachiningTolerance"],
        },
    },
    {
        "id": "specimen_am_and_casting",
        "form": "dyn:Specimen",
        "covers": [
            "gui:specimen_c012", "gui:specimen_c013", "gui:specimen_c015", "gui:specimen_c016",
        ],
        "actions": [set_("dyn:hasManufacturingMethod", ["dyn:3DPrinting", "dyn:Casting"])],
        "expected": {
            "visible_only": ["dyn:hasManufacturedDate"] + _AM_FIELDS + _CAST_FIELDS,
        },
        "note": "gui:ANY over a multi-select list: each method rule matches list membership.",
    },
    {
        "id": "specimen_custom_build_orientation",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c013", "gui:specimen_c014"],
        "actions": [
            set_("dyn:hasManufacturingMethod", ["dyn:3DPrinting"]),
            set_("dyn:hasBuildOrientation", "dyn:CustomOrientation"),
        ],
        "expected": {
            "visible_only": ["dyn:hasManufacturedDate", "dyn:hasBuildAngle"] + _AM_FIELDS,
        },
    },
    {
        "id": "specimen_custom_then_vertical_orientation",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c014"],
        "actions": [
            set_("dyn:hasManufacturingMethod", ["dyn:3DPrinting"]),
            set_("dyn:hasBuildOrientation", "dyn:CustomOrientation"),
            set_("dyn:hasBuildOrientation", "dyn:VerticalOrientation"),
        ],
        "expected": {"visible_only": ["dyn:hasManufacturedDate"] + _AM_FIELDS},
    },
    {
        "id": "specimen_hidden_orientation_hides_build_angle",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c013", "gui:specimen_c014", "gui:specimen_c015"],
        "actions": [
            set_("dyn:hasManufacturingMethod", ["dyn:3DPrinting"]),
            set_("dyn:hasBuildOrientation", "dyn:CustomOrientation"),
            set_("dyn:hasManufacturingMethod", ["dyn:Machining"]),
        ],
        "expected": {
            "visible_only": ["dyn:hasManufacturedDate", "dyn:hasMachiningTolerance"],
            "values": {"dyn:hasBuildOrientation": "dyn:CustomOrientation"},
        },
        "note": (
            "D3 (finding 6 resolved): c013's inverse hides Build Orientation; a hidden "
            "trigger reads as unset, and its visibility change re-runs c014, which hides "
            "Build Angle. The orientation widget keeps its Custom value while hidden."
        ),
    },
    {
        "id": "specimen_orientation_reappears_with_its_value",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c013", "gui:specimen_c014"],
        "actions": [
            set_("dyn:hasManufacturingMethod", ["dyn:3DPrinting"]),
            set_("dyn:hasBuildOrientation", "dyn:CustomOrientation"),
            set_("dyn:hasManufacturingMethod", ["dyn:Machining"]),
            set_("dyn:hasManufacturingMethod", ["dyn:3DPrinting"]),
        ],
        "expected": {
            "visible_only": ["dyn:hasManufacturedDate", "dyn:hasBuildAngle"] + _AM_FIELDS,
            "values": {"dyn:hasBuildOrientation": "dyn:CustomOrientation"},
        },
        "note": (
            "D3: a user-typed value is kept in its hidden widget and drives the rules "
            "again once the field is shown (Build Angle reappears for the kept Custom)."
        ),
    },
    {
        "id": "specimen_heat_treatment_annealed",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c017"],
        "actions": [set_("dyn:hasHeatTreatment", "dyn:AnnealedHT")],
        "expected": {"visible_only": _HT_FIELDS},
    },
    {
        "id": "specimen_heat_treatment_oil_quench",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c017"],
        "actions": [set_("dyn:hasHeatTreatment", "dyn:OilQuenchHT")],
        "expected": {"visible_only": _HT_FIELDS},
    },
    {
        "id": "specimen_heat_treatment_as_received",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c017"],
        "actions": [
            set_("dyn:hasHeatTreatment", "dyn:AnnealedHT"),
            set_("dyn:hasHeatTreatment", "dyn:AsReceivedHT"),
        ],
        "expected": {"visible_only": []},
    },
    {
        "id": "specimen_polished_finish",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c018", "gui:specimen_c019"],
        "actions": [set_("dyn:hasSurfaceFinish", "dyn:PolishedFinish")],
        "expected": {
            "visible_only": ["dyn:hasFinalGritSize", "dyn:hasPolishingCompound"],
            "hidden": ["dyn:hasSurfaceRoughness"],
        },
        "note": "c019 (priority 19) runs first and its inverse hides all three; c018 (18) runs last and wins.",
    },
    {
        "id": "specimen_lapped_finish",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c018", "gui:specimen_c019"],
        "actions": [set_("dyn:hasSurfaceFinish", "dyn:LappedFinish")],
        "expected": {
            "visible_only": [
                "dyn:hasFinalGritSize", "dyn:hasPolishingCompound", "dyn:hasSurfaceRoughness",
            ],
        },
    },
    {
        "id": "specimen_lapped_then_polished_finish",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c018", "gui:specimen_c019"],
        "actions": [
            set_("dyn:hasSurfaceFinish", "dyn:LappedFinish"),
            set_("dyn:hasSurfaceFinish", "dyn:PolishedFinish"),
        ],
        "expected": {"visible_only": ["dyn:hasFinalGritSize", "dyn:hasPolishingCompound"]},
        "note": "History independence: equals a direct Polished pick.",
    },
    {
        "id": "specimen_polished_then_cleared_finish",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c018", "gui:specimen_c019"],
        "actions": [
            set_("dyn:hasSurfaceFinish", "dyn:PolishedFinish"),
            clear("dyn:hasSurfaceFinish"),
        ],
        "expected": {"visible_only": []},
    },
    {
        "id": "specimen_batch_populates_and_cascades",
        "form": "dyn:Specimen",
        "covers": [
            "gui:specimen_c002", "gui:specimen_c001", "gui:specimen_c004", "gui:specimen_c012",
            "gui:specimen_c013", "gui:specimen_c014", "gui:specimen_c021",
        ],
        "actions": [set_("dyn:hasSpecimenBatchID", "dyn:ScnBatch_AM")],
        "expected": {
            "visible_only": (
                ["dyn:hasManufacturedDate", "dyn:hasBuildAngle"] + _AM_FIELDS + _PHASE_FIELDS
            ),
            "read_only": _BATCH_TARGETS,
            "values": {
                "dyn:hasMaterial": "dyn:ScnComposite",
                "dyn:hasManufacturingMethod": ["dyn:3DPrinting"],
                "dyn:hasBuildOrientation": "dyn:CustomOrientation",
                "dyn:hasLayerThickness": {"value": 30.0, "unit": "unit:MicroM"},
                "dyn:hasMachiningTolerance": 0.0,
                "dyn:hasManufacturedDate": "2026-01-15",
                "dyn:hasSpecimenID": _NEXT_SCNC_ID,
            },
            "options": {"dyn:hasStructure": _COMPOSITE_STRUCTURES},
        },
        "note": (
            "Cascade batch -> material -> specimen ID (+ composite visibility + structure "
            "filter), batch -> methods -> AM visibility, batch -> orientation -> build angle. "
            "D4 (finding 4 resolved): the batch's dyn:hasManufacturedDate is populated "
            "(widget_values.set_widget_value has a QDateEdit branch)."
        ),
    },
    {
        "id": "specimen_batch_cleared",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c002", "gui:specimen_c001"],
        "actions": [
            set_("dyn:hasSpecimenBatchID", "dyn:ScnBatch_AM"),
            clear("dyn:hasSpecimenBatchID"),
        ],
        "expected": {
            "visible_only": [],
            "editable": _BATCH_TARGETS,
            "values": {
                "dyn:hasMaterial": None,
                "dyn:hasManufacturingMethod": [],
                "dyn:hasBuildOrientation": None,
                "dyn:hasLayerThickness": 0.0,
                "dyn:hasManufacturedDate": TODAY,
                "dyn:hasSpecimenID": _NO_ID,
            },
            "options": {"dyn:hasStructure": _ALL_STRUCTURES},
        },
        "note": (
            "Clearing resets + unlocks the targets; the date goes back to its construction "
            "default (D4, reset_widget_to_default has a QDateEdit branch). E1 (2026-10-12): "
            "a generated value follows its inputs, so the ID generated from the batch's "
            "material is cleared with it (c001 no longer applies to the placeholder)."
        ),
    },
    {
        "id": "specimen_material_cleared_clears_id",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c001"],
        "actions": [set_("dyn:hasMaterial", "dyn:ScnAlloy"), clear("dyn:hasMaterial")],
        "expected": {"values": {"dyn:hasSpecimenID": _NO_ID, "dyn:hasMaterial": None}},
        "note": "E1: clearing the material clears the ID generated from it.",
    },
    {
        "id": "specimen_batch_then_geometry",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c002", "gui:specimen_c005"],
        "actions": [
            set_("dyn:hasSpecimenBatchID", "dyn:ScnBatch_AM"),
            set_("dyn:hasShape", "dyn:CylindricalShape"),
            set_("dyn:hasOriginalDiameter", 10.0),
        ],
        "expected": {
            "visible_only": (
                _CYLINDER_VISIBLE + ["dyn:hasManufacturedDate", "dyn:hasBuildAngle"]
                + _AM_FIELDS + _PHASE_FIELDS
            ),
            "values": {
                "dyn:hasSpecimenID": _NEXT_SCNC_ID,
                "dyn:hasOriginalCrossSection": _area(78.539816, "unit:MilliM2"),
            },
            "read_only": _BATCH_TARGETS,
        },
        "reorderings": [[1, 2, 0]],
    },
    {
        "id": "specimen_phase_description",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c003", "gui:specimen_c004"],
        "actions": [
            set_("dyn:hasMaterial", "dyn:ScnComposite"),
            set_("dyn:hasPhaseDescription", "dyn:ScnPhases"),
        ],
        "expected": {
            "visible_only": _PHASE_FIELDS,
            "read_only": _PHASE_TARGETS,
            "editable": ["dyn:hasPhaseDescription"],
            "values": {
                "dyn:hasPhase1Material": "dyn:ScnAlloy",
                "dyn:hasPhase2Material": "dyn:ScnComposite",
                "dyn:hasPhase1VolumeFraction": 0.7,
                "dyn:hasPhase2VolumeFraction": 0.3,
            },
        },
    },
    {
        "id": "specimen_phase_description_cleared",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c003"],
        "actions": [
            set_("dyn:hasMaterial", "dyn:ScnComposite"),
            set_("dyn:hasPhaseDescription", "dyn:ScnPhases"),
            clear("dyn:hasPhaseDescription"),
        ],
        "expected": {
            "visible_only": _PHASE_FIELDS,
            "editable": _PHASE_TARGETS,
            "values": {
                "dyn:hasPhase1Material": None,
                "dyn:hasPhase2Material": None,
                "dyn:hasPhase1VolumeFraction": 0.0,
                "dyn:hasPhase2VolumeFraction": 0.0,
            },
        },
    },
    {
        "id": "specimen_hidden_phase_description_releases_phases",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c003", "gui:specimen_c004"],
        "actions": [
            set_("dyn:hasMaterial", "dyn:ScnComposite"),
            set_("dyn:hasPhaseDescription", "dyn:ScnPhases"),
            set_("dyn:hasMaterial", "dyn:ScnAlloy"),
        ],
        "expected": {
            "visible_only": [],
            "editable": _PHASE_TARGETS,
            "values": {
                "dyn:hasPhaseDescription": "dyn:ScnPhases",
                "dyn:hasPhase1Material": None,
                "dyn:hasPhase2Material": None,
                "dyn:hasPhase1VolumeFraction": 0.0,
                "dyn:hasPhase2VolumeFraction": 0.0,
            },
        },
        "note": (
            "D3 (finding 6 resolved): a non-composite hides the phase fields (c004 "
            "inverse). The hidden phase description reads as unset, so c003 releases its "
            "targets (reset, unlocked) as if it were cleared; the description itself keeps "
            "its selection in the hidden widget."
        ),
    },
    {
        "id": "specimen_composite_again_repopulates_phases",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c003", "gui:specimen_c004"],
        "actions": [
            set_("dyn:hasMaterial", "dyn:ScnComposite"),
            set_("dyn:hasPhaseDescription", "dyn:ScnPhases"),
            set_("dyn:hasMaterial", "dyn:ScnAlloy"),
            set_("dyn:hasMaterial", "dyn:ScnComposite"),
        ],
        "expected": {
            "visible_only": _PHASE_FIELDS,
            "read_only": _PHASE_TARGETS,
            "values": {
                "dyn:hasPhaseDescription": "dyn:ScnPhases",
                "dyn:hasPhase1Material": "dyn:ScnAlloy",
                "dyn:hasPhase2VolumeFraction": 0.3,
            },
        },
        "note": "D3: shown again, the kept description drives c003 and repopulates the phases.",
    },
    {
        "id": "specimen_material_shape_method_any_order",
        "form": "dyn:Specimen",
        "covers": [
            "gui:specimen_c001", "gui:specimen_c005", "gui:specimen_c012", "gui:specimen_c015",
        ],
        "actions": [
            set_("dyn:hasMaterial", "dyn:ScnAlloy"),
            set_("dyn:hasShape", "dyn:CylindricalShape"),
            set_("dyn:hasOriginalDiameter", 10.0),
            set_("dyn:hasManufacturingMethod", ["dyn:Machining"]),
        ],
        "expected": {
            "visible_only": (
                _CYLINDER_VISIBLE + ["dyn:hasManufacturedDate", "dyn:hasMachiningTolerance"]
            ),
            "values": {
                "dyn:hasSpecimenID": _NEXT_SCNA_ID,
                "dyn:hasOriginalCrossSection": _area(78.539816, "unit:MilliM2"),
            },
        },
        "reorderings": [[3, 0, 1, 2], [1, 2, 3, 0], [3, 1, 2, 0]],
    },
    # ---------------------------------------------------------------- load path
    {
        "id": "specimen_load_suppresses_generation",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c001", "gui:specimen_c005"],
        "actions": [load({
            "dyn:hasSpecimenID": "DYNML-SCNA-0042",
            "dyn:hasMaterial": "dyn:ScnAlloy",
            "dyn:hasShape": "dyn:CylindricalShape",
            "dyn:hasOriginalDiameter": {"value": 10.0, "unit": "unit:MilliM", "pattern": "quantity_value"},
        })],
        "expected": {
            "visible_only": _CYLINDER_VISIBLE,
            "values": {
                "dyn:hasSpecimenID": "DYNML-SCNA-0042",
                "dyn:hasOriginalCrossSection": {
                    "value": 78.539816, "unit": "unit:MilliM2", "source": "Computed",
                },
            },
        },
        "note": "Loading mode suppresses generation only; visibility and calculation still run.",
    },
    {
        "id": "specimen_load_then_material_change_regenerates",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c001"],
        "actions": [
            load({"dyn:hasSpecimenID": "DYNML-SCNA-0042", "dyn:hasMaterial": "dyn:ScnAlloy"}),
            set_("dyn:hasMaterial", "dyn:ScnComposite"),
        ],
        "expected": {"values": {"dyn:hasSpecimenID": _NEXT_SCNC_ID}},
        "note": "After the load, a user material change overwrites the loaded ID.",
    },
    {
        "id": "specimen_load_id_without_material_keeps_it",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c001"],
        "actions": [load({"dyn:hasSpecimenID": "DYNML-SCNA-0042"})],
        "expected": {"values": {"dyn:hasSpecimenID": "DYNML-SCNA-0042", "dyn:hasMaterial": None}},
        "note": (
            "E1 loading-mode exemption: the load's full pass finds c001 not applicable "
            "(no material) but never clears or regenerates a loaded record's stored ID."
        ),
    },
    {
        "id": "specimen_load_then_material_cleared_clears_id",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c001"],
        "actions": [
            load({"dyn:hasSpecimenID": "DYNML-SCNA-0042", "dyn:hasMaterial": "dyn:ScnAlloy"}),
            clear("dyn:hasMaterial"),
        ],
        "expected": {"values": {"dyn:hasSpecimenID": _NO_ID}},
        "note": (
            "E1: after the load, a user clearing the material clears the ID on an unlocked "
            "form (the specimen form locks a loaded ID; DependencyManager tests pin that)."
        ),
    },
    {
        "id": "specimen_load_stored_area_after_inputs",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c005"],
        "actions": [load({
            "dyn:hasShape": "dyn:CylindricalShape",
            "dyn:hasOriginalDiameter": {"value": 10.0, "unit": "unit:MilliM", "pattern": "quantity_value"},
            "dyn:hasOriginalCrossSection": {"value": 77.0, "unit": "unit:MilliM2", "pattern": "quantity_value"},
        })],
        "expected": {
            "values": {
                "dyn:hasOriginalCrossSection": {
                    "value": 78.539816, "unit": "unit:MilliM2", "source": "Computed",
                },
            },
        },
        "note": (
            "D2 (finding 8 resolved): the load ends with one full pass in priority order, "
            "so a stored calculated value ends equal to the recomputed one whatever the key "
            "order (see the 'before' twin)."
        ),
    },
    {
        "id": "specimen_load_stored_area_before_inputs",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c005"],
        "actions": [load({
            "dyn:hasOriginalCrossSection": {"value": 77.0, "unit": "unit:MilliM2", "pattern": "quantity_value"},
            "dyn:hasShape": "dyn:CylindricalShape",
            "dyn:hasOriginalDiameter": {"value": 10.0, "unit": "unit:MilliM", "pattern": "quantity_value"},
        })],
        "expected": {
            "values": {
                "dyn:hasOriginalCrossSection": {
                    "value": 78.539816, "unit": "unit:MilliM2", "source": "Computed",
                },
            },
        },
        "note": "D2: twin of specimen_load_stored_area_after_inputs; key order does not matter.",
    },
    {
        "id": "specimen_load_unresolved_inputs_clear_target",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c007"],
        "actions": [load({
            "dyn:hasShape": "dyn:CubicShape",
            "dyn:hasOriginalCrossSection": {"value": 77.0, "unit": "unit:MilliM2", "pattern": "quantity_value"},
        })],
        "expected": {
            "visible_only": _CUBE_VISIBLE,
            "values": {"dyn:hasOriginalCrossSection": _EMPTY_AREA},
        },
        "note": (
            "D1/D2: a cube with no side length has no applicable rule whose inputs resolve, "
            "so the load's final pass clears the stored area (the save gate rejects such a "
            "record). Loading mode only defers the clear until every value is in."
        ),
    },
    {
        "id": "specimen_load_batch",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c002", "gui:specimen_c001"],
        "actions": [load({
            "dyn:hasSpecimenID": "DYNML-SCNC-0003",
            "dyn:hasSpecimenBatchID": "dyn:ScnBatch_AM",
        })],
        "expected": {
            "visible_only": (
                ["dyn:hasManufacturedDate", "dyn:hasBuildAngle"] + _AM_FIELDS + _PHASE_FIELDS
            ),
            "read_only": _BATCH_TARGETS,
            "values": {
                "dyn:hasSpecimenID": "DYNML-SCNC-0003",
                "dyn:hasMaterial": "dyn:ScnComposite",
                "dyn:hasManufacturingMethod": ["dyn:3DPrinting"],
                "dyn:hasLayerThickness": 30.0,
            },
        },
        "note": "Populate is not suppressed while loading; the cascaded generation is.",
    },
    {
        "id": "specimen_load_material_then_batch",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c002"],
        "actions": [load({
            "dyn:hasSpecimenID": "DYNML-SCNA-0042",
            "dyn:hasMaterial": "dyn:ScnAlloy",
            "dyn:hasSpecimenBatchID": "dyn:ScnBatch_AM",
        })],
        "expected": {
            "values": {"dyn:hasSpecimenID": "DYNML-SCNA-0042", "dyn:hasMaterial": "dyn:ScnComposite"},
            "read_only": ["dyn:hasMaterial"],
        },
        "note": (
            "D2/D6 (finding 8 resolved): a record whose stored material differs from its "
            "batch's shows the batch material whatever the key order (twin below): the "
            "final pass runs c002's population, so the conflict resolves by rule priority. "
            "The loaded ID is kept (generation stays suppressed during the pass)."
        ),
    },
    {
        "id": "specimen_load_batch_then_material",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c002"],
        "actions": [load({
            "dyn:hasSpecimenID": "DYNML-SCNA-0042",
            "dyn:hasSpecimenBatchID": "dyn:ScnBatch_AM",
            "dyn:hasMaterial": "dyn:ScnAlloy",
        })],
        "expected": {
            "values": {"dyn:hasSpecimenID": "DYNML-SCNA-0042", "dyn:hasMaterial": "dyn:ScnComposite"},
            "read_only": ["dyn:hasMaterial"],
        },
        "note": "D2/D6: twin of specimen_load_material_then_batch; same outcome.",
    },
    {
        "id": "specimen_load_without_batch_keeps_typed_fields",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c002", "gui:specimen_c012", "gui:specimen_c015"],
        "actions": [load({
            "dyn:hasMaterial": "dyn:ScnAlloy",
            "dyn:hasManufacturingMethod": ["dyn:Machining"],
            "dyn:hasMachiningTolerance": {"value": 0.05, "unit": "unit:MilliM", "pattern": "quantity_value"},
        })],
        "expected": {
            "visible_only": ["dyn:hasManufacturedDate", "dyn:hasMachiningTolerance"],
            "editable": _BATCH_TARGETS,
            "values": {
                "dyn:hasMaterial": "dyn:ScnAlloy",
                "dyn:hasManufacturingMethod": ["dyn:Machining"],
                "dyn:hasMachiningTolerance": 0.05,
            },
        },
        "note": (
            "D2: the load's final full pass runs c002 with no batch selected; a full pass "
            "is not a user clearing the trigger, so the population leaves the typed fields "
            "alone (as the evaluator always has) instead of resetting them."
        ),
    },
    {
        "id": "specimen_load_hidden_build_angle_follows_methods",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c013", "gui:specimen_c014", "gui:specimen_c015"],
        "actions": [load({
            "dyn:hasBuildOrientation": "dyn:CustomOrientation",
            "dyn:hasManufacturingMethod": ["dyn:Machining"],
        })],
        "expected": {
            "visible_only": ["dyn:hasManufacturedDate", "dyn:hasMachiningTolerance"],
            "values": {"dyn:hasBuildOrientation": "dyn:CustomOrientation"},
        },
        "note": (
            "D2/D3: a record holding an orientation its methods hide loads with Build "
            "Angle hidden too. The orientation loads first and c014 shows Build Angle; the "
            "machining method then hides the orientation, which now reads as unset, and "
            "that visibility change re-runs c014 (before 2026-10-09 the angle stayed shown)."
        ),
    },
]

# ============================================================================
# dyn:LatticeDesign
# ============================================================================

_TPMS = ["dyn:hasTPMSIsoOffset"]
_STRUT = ["dyn:hasStrutThicknessFraction", "dyn:hasNodeRadiusFraction", "dyn:hasStrutRasterizer"]

_DESIGN: list[Scenario] = [
    {
        "id": "design_fresh_form",
        "form": "dyn:LatticeDesign",
        "covers": [
            "gui:design_c001", "gui:design_c002", "gui:design_c003", "gui:design_c004",
            "gui:design_c006",
        ],
        "actions": [],
        "expected": {"visible_only": _TPMS + _STRUT, "hidden": ["dyn:hasMonoclinicAngle"]},
        "note": (
            "No topology: c006 (gui:noValue) shows both families and hides beta; c001/c002 "
            "are complete (show+hide) so neither inverts. c004's inverse shows beta, then "
            "c003's (lower priority) hides it."
        ),
    },
    {
        "id": "design_gyroid",
        "form": "dyn:LatticeDesign",
        "covers": ["gui:design_c001", "gui:design_c004"],
        "actions": [set_("dyn:hasLatticeType", "dyn:GyroidLattice")],
        "expected": {"visible_only": _TPMS},
    },
    {
        "id": "design_fcc",
        "form": "dyn:LatticeDesign",
        "covers": ["gui:design_c001", "gui:design_c004"],
        "actions": [set_("dyn:hasLatticeType", "dyn:FCCLattice")],
        "expected": {"visible_only": _TPMS},
    },
    {
        "id": "design_simple_cubic",
        "form": "dyn:LatticeDesign",
        "covers": ["gui:design_c002", "gui:design_c004"],
        "actions": [set_("dyn:hasLatticeType", "dyn:SimpleCubicLattice")],
        "expected": {"visible_only": _STRUT},
    },
    {
        "id": "design_monoclinic_p",
        "form": "dyn:LatticeDesign",
        "covers": ["gui:design_c002", "gui:design_c003", "gui:design_c004"],
        "actions": [set_("dyn:hasLatticeType", "dyn:MonoclinicPLattice")],
        "expected": {"visible_only": _STRUT + ["dyn:hasMonoclinicAngle"]},
    },
    {
        "id": "design_monoclinic_c_after_gyroid",
        "form": "dyn:LatticeDesign",
        "covers": ["gui:design_c001", "gui:design_c002", "gui:design_c003"],
        "actions": [
            set_("dyn:hasLatticeType", "dyn:GyroidLattice"),
            set_("dyn:hasLatticeType", "dyn:MonoclinicCLattice"),
        ],
        "expected": {"visible_only": _STRUT + ["dyn:hasMonoclinicAngle"]},
    },
    {
        "id": "design_topology_cleared",
        "form": "dyn:LatticeDesign",
        "covers": [
            "gui:design_c001", "gui:design_c002", "gui:design_c003", "gui:design_c004",
            "gui:design_c006",
        ],
        "actions": [
            set_("dyn:hasLatticeType", "dyn:GyroidLattice"),
            set_("dyn:hasLatticeType", "dyn:MonoclinicCLattice"),
            clear("dyn:hasLatticeType"),
        ],
        "expected": {"visible_only": _TPMS + _STRUT, "hidden": ["dyn:hasMonoclinicAngle"]},
        "note": (
            "D7 (finding 9 resolved): gui:design_c006 (gui:noValue) restores the fresh-form "
            "state, both families shown and beta hidden, whatever topology came before."
        ),
    },
    {
        "id": "design_topology_picked_after_clear",
        "form": "dyn:LatticeDesign",
        "covers": ["gui:design_c006", "gui:design_c002", "gui:design_c003"],
        "actions": [
            set_("dyn:hasLatticeType", "dyn:GyroidLattice"),
            clear("dyn:hasLatticeType"),
            set_("dyn:hasLatticeType", "dyn:MonoclinicPLattice"),
        ],
        "expected": {"visible_only": _STRUT + ["dyn:hasMonoclinicAngle"]},
        "note": "c006 is complete (show+hide), so it applies no inverse once a topology is picked.",
    },
    {
        "id": "design_phase_description",
        "form": "dyn:LatticeDesign",
        "covers": ["gui:design_c005", "gui:design_c001"],
        "actions": [
            set_("dyn:hasPhaseDescription", "dyn:ScnPhases"),
            set_("dyn:hasLatticeType", "dyn:GyroidLattice"),
        ],
        "expected": {
            "visible_only": _TPMS,
            "read_only": _PHASE_TARGETS,
            "values": {
                "dyn:hasPhase1Material": "dyn:ScnAlloy",
                "dyn:hasPhase2Material": "dyn:ScnComposite",
                "dyn:hasPhase1VolumeFraction": 0.7,
                "dyn:hasPhase2VolumeFraction": 0.3,
            },
        },
        "reorderings": [[1, 0]],
    },
    {
        "id": "design_phase_description_cleared",
        "form": "dyn:LatticeDesign",
        "covers": ["gui:design_c005"],
        "actions": [
            set_("dyn:hasPhaseDescription", "dyn:ScnPhases"),
            clear("dyn:hasPhaseDescription"),
        ],
        "expected": {
            "editable": _PHASE_TARGETS,
            "values": {
                "dyn:hasPhase1Material": None,
                "dyn:hasPhase2Material": None,
                "dyn:hasPhase1VolumeFraction": 0.0,
                "dyn:hasPhase2VolumeFraction": 0.0,
            },
        },
    },
]

# ============================================================================
# dyn:SpecimenModel and subclasses
# ============================================================================

_KNOBS = ["dyn:hasMeshStepSize", "dyn:hasMeshSimplify"]
_ESTIMATES = ["dyn:hasEstimatedElementCount", "dyn:hasEstimatedNodeCount"]
_SIZES = [
    set_("dyn:hasModelSizeX", 10.0),
    set_("dyn:hasModelSizeY", 10.0),
    set_("dyn:hasModelSizeZ", 20.0),
    set_("dyn:hasVoxelSize", 0.5),
]
_MODEL_FORMS = ("dyn:SpecimenModel", "dyn:LatticeManufacturingInstance", "dyn:ModelInstance")


def _shape_scenarios() -> list[Scenario]:
    """Cylinder-radius / ring visibility per SpecimenModel subclass form."""
    ring = {
        "dyn:SpecimenModel": ([], []),
        "dyn:LatticeManufacturingInstance": (
            ["dyn:hasRingThickness", "dyn:hasRingExtensionDepth"],
            ["gui:instance_c007", "gui:instance_c008", "gui:instance_c008b"],
        ),
        "dyn:ModelInstance": (
            ["dyn:hasRingThickness"],
            ["gui:instance_c011", "gui:instance_c012", "gui:instance_c012b"],
        ),
    }
    out: list[Scenario] = []
    for form in _MODEL_FORMS:
        ring_fields, ring_rules = ring[form]
        show_rule, hide_rule, empty_rule = ring_rules or (None, None, None)
        tag = form.split(":")[1].lower()

        def covers(*rules: str | None) -> list[str]:
            return [r for r in rules if r]

        out += [
            {
                "id": f"{tag}_fresh_form",
                "form": form,
                "covers": covers(
                    "gui:instance_c001", "gui:instance_c002b", show_rule, empty_rule,
                    "gui:instance_c009", "gui:instance_c010",
                    "gui:instance_c013", "gui:instance_c014", "gui:instance_c015",
                ),
                "actions": [],
                "expected": {"visible_only": []},
                "note": (
                    "Empty format list: c015 inverse shows the estimates, then c013/c014 "
                    "inverses hide them; c010 inverse shows the knobs, then c009's hides them "
                    "(priority order decides)."
                ),
            },
            {
                "id": f"{tag}_cylindrical",
                "form": form,
                "covers": covers("gui:instance_c001", show_rule),
                "actions": [set_("dyn:hasModelShape", "dyn:CylindricalShape")],
                "expected": {"visible_only": ["dyn:hasModelCylinderRadius"] + ring_fields},
            },
            {
                "id": f"{tag}_cubic",
                "form": form,
                "covers": covers("gui:instance_c001", "gui:instance_c002", show_rule, hide_rule),
                "actions": [
                    set_("dyn:hasModelShape", "dyn:CylindricalShape"),
                    set_("dyn:hasModelShape", "dyn:CubicShape"),
                ],
                "expected": {"visible_only": []},
            },
            {
                "id": f"{tag}_dogbone",
                "form": form,
                "covers": covers("gui:instance_c002", hide_rule),
                "actions": [set_("dyn:hasModelShape", "dyn:DogboneShape")],
                "expected": {"visible_only": []},
            },
            {
                "id": f"{tag}_shape_cleared",
                "form": form,
                "covers": covers("gui:instance_c002b", empty_rule),
                "actions": [
                    set_("dyn:hasModelShape", "dyn:CylindricalShape"),
                    clear("dyn:hasModelShape"),
                ],
                "expected": {"visible_only": []},
            },
        ]
    return out


_MODEL: list[Scenario] = _shape_scenarios() + [
    {
        "id": "specimenmodel_stl_output",
        "form": "dyn:SpecimenModel",
        "covers": ["gui:instance_c009", "gui:instance_c010", "gui:instance_c015"],
        "actions": [set_("dyn:hasOutputFormat", ["dyn:STLFormat"])],
        "expected": {"visible_only": _KNOBS},
    },
    {
        "id": "specimenmodel_obj_output",
        "form": "dyn:SpecimenModel",
        "covers": ["gui:instance_c010", "gui:instance_c015"],
        "actions": [set_("dyn:hasOutputFormat", ["dyn:OBJFormat"])],
        "expected": {"visible_only": []},
    },
    {
        "id": "specimenmodel_npz_output",
        "form": "dyn:SpecimenModel",
        "covers": ["gui:instance_c010", "gui:instance_c015"],
        "actions": [set_("dyn:hasOutputFormat", ["dyn:NPZFormat"])],
        "expected": {"visible_only": []},
    },
    {
        "id": "specimenmodel_kfile_estimates",
        "form": "dyn:SpecimenModel",
        "covers": [
            "gui:instance_c013", "gui:instance_c014", "gui:instance_c010", "gui:instance_c015",
        ],
        "actions": [set_("dyn:hasOutputFormat", ["dyn:KFileFormat"])] + _SIZES,
        "expected": {
            "visible_only": _ESTIMATES,
            "values": {
                "dyn:hasEstimatedElementCount": 16000,
                "dyn:hasEstimatedNodeCount": 18081,
            },
        },
        "reorderings": [[1, 2, 3, 4, 0], [4, 0, 3, 2, 1]],
        "note": "Cascade output format -> element count; bbox 20 x 20 x 40 voxels, nodes 21 x 21 x 41.",
    },
    {
        "id": "specimenmodel_kfile_mixed_size_units",
        "form": "dyn:LatticeManufacturingInstance",
        "covers": ["gui:instance_c013", "gui:instance_c014"],
        "actions": [
            set_("dyn:hasOutputFormat", ["dyn:KFileFormat"]),
            set_("dyn:hasModelSizeX", {"value": 1.0, "unit": "unit:CentiM"}),
        ] + _SIZES[1:],
        "expected": {
            "values": {
                "dyn:hasEstimatedElementCount": 16000,
                "dyn:hasEstimatedNodeCount": 18081,
            },
        },
    },
    {
        "id": "specimenmodel_stl_and_kfile",
        "form": "dyn:SpecimenModel",
        "covers": [
            "gui:instance_c009", "gui:instance_c010", "gui:instance_c013",
            "gui:instance_c014", "gui:instance_c015",
        ],
        "actions": [set_("dyn:hasOutputFormat", ["dyn:STLFormat", "dyn:KFileFormat"])],
        "expected": {"visible_only": _KNOBS + _ESTIMATES},
        "note": (
            "Conflicting rules settle by priority: c010 (31) hides the knobs, c009 (30) "
            "shows them last; c015 (42) hides the estimates, c013/c014 show them last."
        ),
    },
    {
        "id": "specimenmodel_kfile_voxel_cleared",
        "form": "dyn:SpecimenModel",
        "covers": ["gui:instance_c013", "gui:instance_c014"],
        "actions": [set_("dyn:hasOutputFormat", ["dyn:KFileFormat"])] + _SIZES + [
            clear("dyn:hasVoxelSize"),
        ],
        "expected": {
            "visible_only": _ESTIMATES,
            "values": {"dyn:hasEstimatedElementCount": 0, "dyn:hasEstimatedNodeCount": 0},
        },
        "note": "Pins the clear-on-missing-input change for a plain QSpinBox target.",
    },
    {
        "id": "specimenmodel_kfile_then_stl",
        "form": "dyn:SpecimenModel",
        "covers": ["gui:instance_c013", "gui:instance_c015", "gui:instance_c009"],
        "actions": [set_("dyn:hasOutputFormat", ["dyn:KFileFormat"])] + _SIZES + [
            set_("dyn:hasOutputFormat", ["dyn:STLFormat"]),
        ],
        "expected": {
            "visible_only": _KNOBS,
            "values": {"dyn:hasEstimatedElementCount": 0, "dyn:hasEstimatedNodeCount": 0},
        },
        "note": (
            "D3 (finding 3 resolved): deselecting K-file hides the estimates, and a hidden "
            "calculated target is cleared instead of keeping stale values."
        ),
    },
    {
        "id": "specimenmodel_kfile_again_recomputes",
        "form": "dyn:SpecimenModel",
        "covers": ["gui:instance_c013", "gui:instance_c014", "gui:instance_c015"],
        "actions": [set_("dyn:hasOutputFormat", ["dyn:KFileFormat"])] + _SIZES + [
            set_("dyn:hasOutputFormat", ["dyn:STLFormat"]),
            set_("dyn:hasOutputFormat", ["dyn:KFileFormat"]),
        ],
        "expected": {
            "visible_only": _ESTIMATES,
            "values": {
                "dyn:hasEstimatedElementCount": 16000,
                "dyn:hasEstimatedNodeCount": 18081,
            },
        },
        "note": "D1/D3: shown again with every input filled, the estimates are recomputed.",
    },
    {
        "id": "specimenmodel_kfile_then_cleared_formats",
        "form": "dyn:SpecimenModel",
        "covers": ["gui:instance_c013", "gui:instance_c015", "gui:instance_c010"],
        "actions": [
            set_("dyn:hasOutputFormat", ["dyn:KFileFormat"]),
            clear("dyn:hasOutputFormat"),
        ],
        "expected": {"visible_only": []},
    },
]

# ============================================================================
# dyn:SHPBCompression
# ============================================================================

_PULSE_TARGETS = [
    "dyn:hasPulseDuration", "dyn:hasPulseLength", "dyn:hasPulseSpeed",
    "dyn:hasPulseStrainAmplitude", "dyn:hasPulseStressAmplitude",
]
_PULSE_RULES = [
    "gui:shpb_calc_001", "gui:shpb_calc_002", "gui:shpb_calc_003",
    "gui:shpb_calc_004", "gui:shpb_calc_005",
]
_SHPB_INPUTS = [
    set_("dyn:hasStrikerVelocity", 10.0),
    set_("dyn:hasStrikerBar", "dyn:ScnStriker300"),
    set_("dyn:hasIncidentBar", "dyn:ScnIncident"),
]
_BAR_DISPLAY = {
    "gui:shpb_c002": {
        "dyn:hasMaterial": "Scenario Alloy",
        "dyn:hasWaveSpeed": "5000.000 m/s",
        "dyn:hasElasticModulus": "200000.000 MPa",
        "dyn:hasDensity": "8.000 g/cm³",
    },
}
_PULSES = {
    "dyn:hasPulseDuration": {"value": 0.12, "unit": "unit:MilliSEC", "source": "Computed"},
    "dyn:hasPulseLength": {"value": 600.0, "unit": "unit:MilliM", "source": "Computed"},
    "dyn:hasPulseSpeed": {"value": 5000.0, "unit": "unit:M-PER-SEC", "source": "Computed"},
    "dyn:hasPulseStrainAmplitude": {"value": 0.001, "unit": "unit:UNITLESS", "source": "Computed"},
    "dyn:hasPulseStressAmplitude": {"value": 200.0, "unit": "unit:MegaPA", "source": "Computed"},
}


def _cleared(field: str, unit: str) -> dict:
    return {field: {"value": 0.0, "unit": unit, "uncertainty": None, "source": None}}


_SHPB: list[Scenario] = [
    {
        "id": "shpb_fresh_form",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_c001", "gui:shpb_c002", "gui:shpb_c003"] + _PULSE_RULES,
        "actions": [],
        "expected": {
            "visible_only": [],
            "values": {t: {"value": 0.0, "source": None} for t in _PULSE_TARGETS},
            "display": {"gui:shpb_c002": {}},
        },
    },
    {
        "id": "shpb_tailored_gap_trap",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_c001"],
        "actions": [set_("dyn:hasMomentumTrap", "dyn:MomentumTrap_TailoredGap")],
        "expected": {"visible_only": ["dyn:hasMomentumTrapTailoredDistance"]},
    },
    {
        "id": "shpb_full_trap",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_c001"],
        "actions": [
            set_("dyn:hasMomentumTrap", "dyn:MomentumTrap_TailoredGap"),
            set_("dyn:hasMomentumTrap", "dyn:MomentumTrap_Full"),
        ],
        "expected": {"visible_only": []},
    },
    {
        "id": "shpb_pulse_shaper_selected",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_c003"],
        "actions": [set_("dyn:hasPulseShaper", "dyn:ScnShaper")],
        "expected": {
            "visible_only": ["dyn:hasPulseShaperFinalDiameter", "dyn:hasPulseShaperFinalThickness"],
        },
    },
    {
        "id": "shpb_pulse_shaper_cleared",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_c003"],
        "actions": [
            set_("dyn:hasPulseShaper", "dyn:ScnShaper"),
            clear("dyn:hasPulseShaper"),
        ],
        "expected": {"visible_only": []},
    },
    {
        "id": "shpb_pulse_any_input_order",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_c002"] + _PULSE_RULES,
        "actions": _SHPB_INPUTS,
        "expected": {"values": _PULSES, "display": _BAR_DISPLAY},
        "reorderings": [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]],
        "note": "9e1433fd: every pulse calc triggers on the bars it reads, so all six input orders agree.",
    },
    {
        "id": "shpb_striker_only",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_c002", "gui:shpb_calc_001", "gui:shpb_calc_002"],
        "actions": [set_("dyn:hasStrikerBar", "dyn:ScnStriker300")],
        "expected": {
            "display": _BAR_DISPLAY,
            "values": {
                "dyn:hasPulseLength": _PULSES["dyn:hasPulseLength"],
                "dyn:hasPulseDuration": {"value": 0.0, "source": None},
                "dyn:hasPulseSpeed": {"value": 0.0, "source": None},
            },
        },
    },
    {
        "id": "shpb_striker_swap",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_calc_001", "gui:shpb_calc_002"],
        "actions": _SHPB_INPUTS + [set_("dyn:hasStrikerBar", "dyn:ScnStriker450")],
        "expected": {
            "values": {
                "dyn:hasPulseDuration": {"value": 0.18, "unit": "unit:MilliSEC"},
                "dyn:hasPulseLength": {"value": 900.0, "unit": "unit:MilliM"},
                "dyn:hasPulseSpeed": 5000.0,
            },
        },
    },
    {
        "id": "shpb_velocity_uncertainty",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_calc_004", "gui:shpb_calc_005", "gui:shpb_calc_003"],
        "actions": [
            set_("dyn:hasStrikerVelocity", {"value": 10.0, "uncertainty": 0.2}),
        ] + _SHPB_INPUTS[1:],
        "expected": {
            "values": {
                "dyn:hasPulseStrainAmplitude": {"value": 0.001, "uncertainty": 2e-5},
                "dyn:hasPulseStressAmplitude": {"value": 200.0, "uncertainty": 4.0},
                "dyn:hasPulseSpeed": {"value": 5000.0, "uncertainty": None},
            },
        },
        "note": "Only flat (widget) inputs carry uncertainty; bar-individual inputs are exact.",
    },
    {
        "id": "shpb_incident_bar_cleared",
        "form": "dyn:SHPBCompression",
        "covers": _PULSE_RULES,
        "actions": _SHPB_INPUTS + [clear("dyn:hasIncidentBar")],
        "expected": {
            "values": {
                **_cleared("dyn:hasPulseDuration", "unit:MilliSEC"),
                **_cleared("dyn:hasPulseSpeed", "unit:M-PER-SEC"),
                **_cleared("dyn:hasPulseStrainAmplitude", "unit:UNITLESS"),
                **_cleared("dyn:hasPulseStressAmplitude", "unit:MegaPA"),
                "dyn:hasPulseLength": _PULSES["dyn:hasPulseLength"],
            },
            "display": _BAR_DISPLAY,
        },
        "note": "Clear-on-missing-input: only the rules reading the incident bar clear.",
    },
    {
        "id": "shpb_striker_bar_cleared",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_c002", "gui:shpb_calc_001", "gui:shpb_calc_002"],
        "actions": _SHPB_INPUTS + [clear("dyn:hasStrikerBar")],
        "expected": {
            "values": {
                **_cleared("dyn:hasPulseDuration", "unit:MilliSEC"),
                **_cleared("dyn:hasPulseLength", "unit:MilliM"),
                "dyn:hasPulseSpeed": _PULSES["dyn:hasPulseSpeed"],
                "dyn:hasPulseStrainAmplitude": _PULSES["dyn:hasPulseStrainAmplitude"],
                "dyn:hasPulseStressAmplitude": _PULSES["dyn:hasPulseStressAmplitude"],
            },
            "display": {"gui:shpb_c002": {}},
        },
    },
    {
        "id": "shpb_velocity_cleared",
        "form": "dyn:SHPBCompression",
        "covers": ["gui:shpb_calc_004", "gui:shpb_calc_005", "gui:shpb_calc_001"],
        "actions": _SHPB_INPUTS + [clear("dyn:hasStrikerVelocity")],
        "expected": {
            "values": {
                **_cleared("dyn:hasPulseStrainAmplitude", "unit:UNITLESS"),
                **_cleared("dyn:hasPulseStressAmplitude", "unit:MegaPA"),
                "dyn:hasPulseDuration": _PULSES["dyn:hasPulseDuration"],
                "dyn:hasPulseLength": _PULSES["dyn:hasPulseLength"],
                "dyn:hasPulseSpeed": _PULSES["dyn:hasPulseSpeed"],
            },
        },
        "note": "Velocity is a trigger of every pulse rule but an input of strain/stress only.",
    },
]

# ============================================================================
# dyn:SpecimenBatchID
# ============================================================================

_BATCH: list[Scenario] = [
    {
        "id": "batch_fresh_form",
        "form": "dyn:SpecimenBatchID",
        "covers": [
            "gui:specimen_batch_c001", "gui:specimen_batch_c002", "gui:specimen_batch_c003",
            "gui:specimen_batch_c005", "gui:specimen_batch_c006",
        ],
        "actions": [],
        "expected": {"visible_only": []},
    },
    {
        "id": "batch_am",
        "form": "dyn:SpecimenBatchID",
        "covers": ["gui:specimen_batch_c003"],
        "actions": [set_("dyn:hasManufacturingMethod", ["dyn:3DPrinting"])],
        "expected": {"visible_only": _AM_FIELDS},
    },
    {
        "id": "batch_custom_orientation",
        "form": "dyn:SpecimenBatchID",
        "covers": ["gui:specimen_batch_c003"],
        "actions": [
            set_("dyn:hasManufacturingMethod", ["dyn:3DPrinting"]),
            set_("dyn:hasBuildOrientation", "dyn:CustomOrientation"),
        ],
        "expected": {"visible_only": _AM_FIELDS},
        "note": (
            "D5 (finding 7 resolved): gui:specimen_batch_c004 is removed; its only target, "
            "dyn:hasBuildAngle (rdfs:domain dyn:Specimen only), is not on this form."
        ),
    },
    {
        "id": "batch_machining_and_casting",
        "form": "dyn:SpecimenBatchID",
        "covers": [
            "gui:specimen_batch_c003", "gui:specimen_batch_c005", "gui:specimen_batch_c006",
        ],
        "actions": [set_("dyn:hasManufacturingMethod", ["dyn:Machining", "dyn:Casting"])],
        "expected": {"visible_only": ["dyn:hasMachiningTolerance"] + _CAST_FIELDS},
    },
    {
        "id": "batch_methods_switched",
        "form": "dyn:SpecimenBatchID",
        "covers": [
            "gui:specimen_batch_c003", "gui:specimen_batch_c005", "gui:specimen_batch_c006",
        ],
        "actions": [
            set_("dyn:hasManufacturingMethod", ["dyn:3DPrinting", "dyn:Machining"]),
            set_("dyn:hasManufacturingMethod", ["dyn:Casting"]),
        ],
        "expected": {"visible_only": _CAST_FIELDS},
    },
    {
        "id": "batch_load_shows_model_and_porosity",
        "form": "dyn:SpecimenBatchID",
        "covers": ["gui:specimen_batch_c001", "gui:specimen_batch_c002", "gui:specimen_batch_c006"],
        "actions": [load({
            "dyn:hasModel": ["dyn:ScnLMI"],
            "dyn:hasObservedPorosity": ["dyn:ScnPorosity"],
            "dyn:hasManufacturingMethod": ["dyn:Casting"],
        })],
        "expected": {
            "visible_only": ["dyn:hasModel", "dyn:hasObservedPorosity"] + _CAST_FIELDS,
            "values": {
                "dyn:hasModel": ["dyn:ScnLMI"],
                "dyn:hasObservedPorosity": ["dyn:ScnPorosity"],
            },
        },
        "note": "Self-triggered show rules: only a loaded value reveals these (users cannot set hidden fields).",
    },
]

# ============================================================================
# dyn:PINNHyperparameterConfig
# ============================================================================

_CAMPAIGN = ["dyn:hasEnsembleMemberCount", "dyn:hasDiscardFailingMembers", "dyn:hasStopAtPhase1Swap"]

_CALIBRATION: list[Scenario] = [
    {
        "id": "pinn_fresh_form",
        "form": "dyn:PINNHyperparameterConfig",
        "covers": ["gui:calibration_c001", "gui:calibration_c002"],
        "actions": [],
        "expected": {"visible_only": [], "values": {"dyn:hasEnsembleEnabled": False}},
        "note": "756bac64: an unchecked box matches whenValue \"false\", so c002 itself hides.",
    },
    {
        "id": "pinn_campaign_on",
        "form": "dyn:PINNHyperparameterConfig",
        "covers": ["gui:calibration_c001", "gui:calibration_c002"],
        "actions": [set_("dyn:hasEnsembleEnabled", True)],
        "expected": {"visible_only": _CAMPAIGN},
        "note": "c002 not met -> hide-only inverse shows; c001 met shows.",
    },
    {
        "id": "pinn_campaign_toggled_off",
        "form": "dyn:PINNHyperparameterConfig",
        "covers": ["gui:calibration_c001", "gui:calibration_c002"],
        "actions": [set_("dyn:hasEnsembleEnabled", True), set_("dyn:hasEnsembleEnabled", False)],
        "expected": {"visible_only": []},
    },
]

# ============================================================================
# dyn:Bar
# ============================================================================

_BAR: list[Scenario] = [
    {
        "id": "bar_cross_section_on_subclass_form",
        "form": "dyn:IncidentBar",
        "covers": ["gui:bar_c001"],
        "actions": [set_("dyn:hasOriginalDiameter", 19.05)],
        "expected": {
            "values": {
                "dyn:hasOriginalCrossSection": {
                    "value": 285.022957, "unit": "unit:MilliM2", "uncertainty": None,
                    "source": "Computed",
                },
            },
        },
        "note": "A dyn:Bar rule reaches the dyn:IncidentBar form through the rdfs:subClassOf walk.",
    },
    {
        "id": "bar_cross_section_inch_with_uncertainty",
        "form": "dyn:Bar",
        "covers": ["gui:bar_c001"],
        "actions": [set_("dyn:hasOriginalDiameter", {"value": 0.75, "unit": "unit:IN", "uncertainty": 0.001})],
        "expected": {
            "values": {"dyn:hasOriginalCrossSection": _area(0.441786, "unit:IN2", 0.00117810)},
        },
        "note": (
            "u(A) = pi (d/2) u(d) = 0.00117810 in^2, kept to 6 significant figures (E2); "
            "the old 6-decimal uncertainty spinbox showed 0.001178."
        ),
    },
    {
        "id": "bar_diameter_cleared_clears_area",
        "form": "dyn:Bar",
        "covers": ["gui:bar_c001"],
        "actions": [set_("dyn:hasOriginalDiameter", 19.05), clear("dyn:hasOriginalDiameter")],
        "expected": {"values": {"dyn:hasOriginalCrossSection": _EMPTY_AREA}},
        "note": (
            "D1 (finding 2 resolved): the rule's gui:anyValue shortcut still treats 0.0 "
            "as no value (condition semantics unchanged), so the rule does not apply; a "
            "calculated target with no applicable rule whose inputs resolve is cleared."
        ),
    },
    {
        "id": "bar_fresh_form",
        "form": "dyn:Bar",
        "covers": ["gui:bar_c001"],
        "actions": [],
        "expected": {"values": {"dyn:hasOriginalCrossSection": _EMPTY_AREA}},
    },
]

SCENARIOS: list[Scenario] = _SPECIMEN + _DESIGN + _MODEL + _SHPB + _BATCH + _CALIBRATION + _BAR
