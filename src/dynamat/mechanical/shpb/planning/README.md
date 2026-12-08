# SHPB Shot Planning (`mechanical/shpb/planning`)

Works out a whole SHPB shot (pressure, velocity, stresses, strain) from any one of them, before the test.

## Role in the Platform

The rest of the toolkit analyses a test that was fired. This subpackage answers the questions asked before:

- Which pressure or velocity gives 500 MPa in the incident bar with this striker?
- How hard must the striker be fired for 10 % strain in this material?
- What response does this velocity give?

It joins three things the platform already has: the recorded shots (pressure to velocity, and the pulse shape each shaper gives), the catalog and calibration cards (bars, material, flow stress), and the SHPB forward solver. It has no Qt and writes nothing; the GUI's shot predictor is a view on it.

```
test records ── LaunchHistory ── fit_launch ─────── LaunchCurve ─┐
                              └─ typical_ramps ──── PulseRamps ──┤
catalog ─────── read_bar, read_material ─────────────────────────┼─ ShotSetup ── plan_shot ── Shot
calibration run ── card_law ── FlowLaw ──┐                       │
catalog ────────── power_law ─ PowerLaw ─┴─ any StressSource ────┘
```

## Three Stresses

| Name | Definition | Where |
|---|---|---|
| Incident stress | `rho c V / 2`: the pulse in the incident bar (two thirds of it with a closed momentum trap) | `Shot.incident_stress` |
| Applied stress | incident stress × `A_bar / A_specimen`: the same force on the specimen's original area | `Shot.applied_stress` |
| Specimen stress | the flow stress the solver predicts | `Shot.response.stress`, `Shot.peak_stress` |

The applied stress is what the pulse could put on the specimen, not what the specimen carries: the rest is reflected.

## Ontology Terms Used

Classes and individuals:
- `dyn:SHPBCompression` — the tests read
- `dyn:MomentumTrap_Full` — the trap state that takes a third of the pulse

Properties read from test records:
- `dyn:hasStrikerBar`, `dyn:hasIncidentBar`, `dyn:hasPulseShaper`, `dyn:hasMomentumTrap`, `dyn:hasTestDate`
- `dyn:hasStrikerLaunchPressure` — `qudt:QuantityValue`, converted from its own unit

Properties read from the catalog (converted from each property's `dyn:hasUnit`):
- `dyn:hasMaterial`, `dyn:hasOriginalLength`, `dyn:hasOriginalDiameter`, `dyn:hasOriginalCrossSection`
- `dyn:hasDensity`, `dyn:hasWaveSpeed`, `dyn:hasElasticModulus`, `dyn:hasYieldStrength`
- `dyn:hasSpecificHeat`, `dyn:hasMeltingPoint`, `dyn:hasTaylorQuinneyCoefficient`
- `dyn:hasHardeningConstant`, `dyn:hasHardeningExponent` — with the yield strength, the power law of a material without a card

## Public API

Plan:
- `plan_shot(setup, target, value, n_eval=1000) -> Shot` — `target` is `"pressure"`, `"velocity"`, `"incident_stress"`, `"applied_stress"` or `"strain"` (true); SI units
- `ShotSetup` — bars, striker, specimen, material, flow stress, ramps, launch curve
- `Shot` — every quantity, the predicted response, and `warnings` as sentences

Recorded shots:
- `LaunchHistory(om, roots=None).family(striker) -> list[LaunchShot]` — every shot with a striker of the same material and diameter
- `fit_launch(family, striker, striker_length, on=None) -> LaunchCurve | None`
- `typical_ramps(family, striker, shaper, on=None) -> PulseRamps | None`
- `measure_incident_pulse(time, strain) -> IncidentPulse | None`, `trap_share(trap) -> float`

Catalog:
- `read_bar`, `read_material`, `read_yield_strength`, `material_of`, `read_si` — raise `MissingCatalogValue` naming what is absent
- `card_law(run, material) -> FlowLaw` — a calibration run's card, any registry model
- `power_law(om, material_uri) -> PowerLaw` — `sigma_y + K * eps**n` from the catalog, for a material without a card; pair it with `read_material(..., heating=False)`, which needs no thermal values

## Usage

```python
import math

from dynamat.mechanical.shpb.planning import (
    LaunchHistory, ShotSetup, card_law, fit_launch, plan_shot, read_bar,
    read_material, read_si, typical_ramps,
)
from dynamat.models.calibration.pinn.forward.inputs import SpecimenGeometry
from dynamat.ontology import OntologyManager
from dynamat.ontology.query.calibration_browse_queries import CalibrationBrowseQueries

om = OntologyManager()
dyn = "https://dynamat.utep.edu/ontology#"
striker = dyn + "StrikerBar_SC350_12in_0375in"
length = read_si(om, striker, "hasOriginalLength")["hasOriginalLength"]
family = LaunchHistory(om).family(striker)
material = read_material(om, "dyn:SS316")
run = CalibrationBrowseQueries(om).list_runs_for_material("dyn:SS316")[0]

setup = ShotSetup(
    bar=read_bar(om, "dyn:IncidentBar_SC350_8ft_0375in"),
    striker_length=length,
    specimen=SpecimenGeometry(height=6.35e-3, area=math.pi * (6.35e-3 / 2) ** 2),
    material=material,
    source=card_law(run, material),
    ramps=typical_ramps(family, striker, dyn + "PulseShaper_CU101_3mm_381um"),
    launch=fit_launch(family, striker, length),
)
shot = plan_shot(setup, "incident_stress", 500e6)
print(shot.velocity, om.domain_queries.convert_si_to_unit(shot.pressure, "unit:PSI"))
```

## Dependencies

**Upstream** (imports from):
- `dynamat.models.calibration.pinn.forward` — `shpb_predict` and its input dataclasses
- `dynamat.models.constitutive` — `FlowLaw`, `StressSource`, the model registry
- `dynamat.ontology.consensus.measured_tests` — `MeasuredTestIndex`, the record reader shared with the consensus
- `numpy`, `scipy.optimize`, `pandas`, `rdflib`

**Downstream** (imported by): nothing yet; the Forward Solver tab is to be rebuilt on it.

## Notes / Gotchas

- **Velocity comes from the pulse, not the laser.** `dyn:hasStrikerVelocity` depends on the gate's distance from the bar end, which early records do not hold. The plateau strain gives `V = 2 c * plateau`. `pulse.py` is the only place that says so.
- **A closed momentum trap takes a third of the pulse.** The records show it (see `pulse.py`), and `LaunchHistory` corrects for it. A plan for a closed trap must set `ShotSetup.pulse_share = trap_share(trap)`; the default is a trap with a gap, or none.
- **The launch curve follows the gun.** `P0` comes from the whole family, the scale from the striker's last 20 shots. To compare a recorded test with its prediction, pass `on=<test date>` and leave the test out of `family`: SS316 tests from 2025 predicted with today's gun read 6 % slow and 16 % low in peak strain, with the gun of their date 0.4 % and 2 %.
- **Accuracy on SS316** (25 tests, each predicted from its pressure alone with itself left out, medians): velocity -0.4 %, peak true strain -1.7 % (typical error 7 %), peak true stress +2.0 % (typical error 4 %) with the JC ensemble card; the ZA card is the same within 1 %. Measured 2026-12-08. The card was calibrated on these tests, so this checks the launch curve, the pulse and the solver, not the card.
- **A card needs its reference strain rate.** `card_law` refuses one without; a guess of 1 /s reads the SS316 JC card 50 % high.
- **The power law has no rate or temperature effect.** With quasi-static values it predicts too little stress and too much strain at SHPB rates. Use a card where one exists.
- **Cost.** The first `family` call of a session reads every test record and its signal (5 to 20 s on 390 tests), later ones 0.2 s. A plan takes 0.3 s, a strain target 1.5 s, with a card; a network as the source is about 30 times slower.

## See Also

- [`../README.md`](../README.md) — the SHPB toolkit.
- `src/dynamat/models/calibration/pinn/forward/` — the solver.
- `src/dynamat/models/constitutive/README.md` — stress sources and the model registry.
- `src/dynamat/ontology/consensus/README.md` — the shared record reader.
