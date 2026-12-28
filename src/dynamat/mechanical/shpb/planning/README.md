# SHPB Shot Planning (`mechanical/shpb/planning`)

Works out a whole SHPB shot (pressure, velocity, stresses, strain) from any one of them, before the test.

## Role in the Platform

The rest of the toolkit analyses a test that was fired. This subpackage answers the questions asked before:

- Which pressure or velocity gives 500 MPa in the incident bar with this striker?
- How hard must the striker be fired for 10 % strain in this material?
- What response does this velocity give?

and, for a test that was fired: how close would the answer have been?

It joins three things the platform already has: the recorded shots (pressure to velocity, and the pulse shape each shaper gives), the catalog and calibration cards (bars, material, flow stress), and the SHPB forward solver. It has no Qt and writes nothing; the GUI's shot predictor is a view on it.

```
test records ── LaunchHistory ── fit_launch ─────── LaunchCurve ─┐
                              └─ typical_ramps ──── PulseRamps ──┤
catalog ─────── read_bar, read_material ─────────────────────────┼─ ShotSetup ── plan_shot ── Shot
calibration run ── card_law ── FlowLaw ──┐                       │
catalog ────────── power_law ─ PowerLaw ─┴─ any StressSource ────┘
```

`prepare_setup` does the middle column in one call.

## Recorded Tests

`compare_test` predicts a recorded test up to four ways. Each adds one thing that can be wrong:

| Method | Given | Tests |
|---|---|---|
| `direct` | measured strain, strain rate and temperature | the material law |
| `constant_rate` | mean strain rate, peak strain | the law, integrated without bars |
| `measured_pulse` | the recorded incident pulse | + bars and equilibrium |
| `from_pressure` | the launch pressure alone | + launch curve and pulse shape |

`read_recorded_shot` gives a recorded test in a plan's terms instead, to set beside plans: velocity `2 c ε / share` from the incident plateau (as the launch history reads it), incident stress `ρ c² ε` (a plan's `share ρ c V / 2`), applied stress, peak strain and stress, mean strain rate, bar-end travel, and the three bar pulses turned positive-compressive, the solver's sign; with the momentum trap gap on record.

Both read a test up to the operator's response end (`dyn:hasResponseEndIndex`, `RecordedTest.response_end`), as every consumer of a record does (`dynamat.mechanical.shpb.io.response_end`): the measured strain, rate, stress and bar pulses, their peaks and the errors stop there, and so does the `measured_pulse` solve. The incident pulse is the loading and is read whole for the velocity, the bar-end travel and the `measured_pulse` input.

## The Momentum Trap Gap

With a tailored gap (`dyn:hasMomentumTrapTailoredDistance`, between the cap and the incident momentum trap) the trap closes once the incident bar's impact end has moved by the gap. The end moves at the particle velocity `c ε(t)`, so `bar_end_travel` integrates `u(t) = c ∫ ε dt` over a pulse, planned or recorded:

| Distance | Definition | Planned pulse |
|---|---|---|
| `BarEndTravel.to_fall` | up to where the pulse starts to fall (last at 85 % of its plateau) | grows with the fall time |
| `BarEndTravel.whole` | over the whole pulse: the widest gap that still closes | `share V L / c`, the striker's momentum over the bar's impedance, whatever the shaper |

`to_fall` is the gap the lab sets: over the 235 recorded tests with a gap on record, the gap is 1.03 times the recorded `to_fall` (median, middle half 1.00 to 1.09) and 0.94 times `whole`. `plan_shot(setup, "trap_gap", gap)` gives the velocity whose `to_fall` is the gap; the pulse's shape does not depend on the velocity, so it is one division.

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
- `dyn:hasStrikerLaunchPressure`, `dyn:hasMomentumTrapTailoredDistance` — `qudt:QuantityValue`, converted from its own unit
- `dyn:performedOn` — the specimen

Properties read from specimen records:
- `dyn:hasMaterial`, `dyn:hasSpecimenID`, `dyn:hasOriginalHeight`, `dyn:hasOriginalCrossSection`, `dyn:hasOriginalDiameter`

Properties read from the catalog (converted from each property's `dyn:hasUnit`):
- `dyn:hasMaterial`, `dyn:hasOriginalLength`, `dyn:hasOriginalDiameter`, `dyn:hasOriginalCrossSection`
- `dyn:hasDensity`, `dyn:hasWaveSpeed`, `dyn:hasElasticModulus`, `dyn:hasYieldStrength`
- `dyn:hasSpecificHeat`, `dyn:hasMeltingPoint`, `dyn:hasTaylorQuinneyCoefficient`
- `dyn:hasHardeningConstant`, `dyn:hasHardeningExponent` — with the yield strength, the power law of a material without a card

## Public API

Plan:
- `plan_shot(setup, target, value, n_eval=1000) -> Shot` — `target` is `"pressure"`, `"velocity"`, `"incident_stress"`, `"applied_stress"`, `"strain"` (true) or `"trap_gap"`; SI units
- `prepare_setup(om, history, *, bar, striker, specimen, material, source, shaper, trap, ramps, on, without, ranges) -> ShotSetup` — from catalog URIs and the recorded shots
- `ShotSetup` — bars, striker, specimen, material, flow stress, ramps, launch curve, and the `ranges` of the card behind the flow stress; `travel(velocity)`
- `Shot` — every quantity, the predicted response, the bar-end `travel`, the `trap_gap` it started from, and `warnings` as sentences (with where the response leaves the card's ranges)
- `shot.history_warnings(ranges, time, stress, strain, strain_rate, tstar) -> tuple[str, ...]` — where a specimen history leaves a card's ranges, over the loader's loading window while the specimen flows

Recorded shots:
- `LaunchHistory(om, roots=None).family(striker) -> list[LaunchShot]` — every shot with a striker of the same material and diameter
- `fit_launch(family, striker, striker_length, on=None) -> LaunchCurve | None`
- `typical_ramps(family, striker, shaper, on=None) -> PulseRamps | None`
- `bar_end_travel(time, strain, wave_speed) -> BarEndTravel | None` — the momentum trap's gap

Recorded tests:
- `list_specimens(om, material) -> list[SpecimenRef]`, `read_specimen(om, uri) -> SpecimenGeometry`
- `LaunchHistory.tests(specimens) -> list[RecordedTest]` — the analysed tests of those specimens, each with the trap gap and the response end on record
- `compare_test(om, history, test, material, source, methods=METHODS, specimen_roots=None, ranges=None) -> Comparison` — measurement, predictions, errors, why a method was skipped, and (`warnings`) where the test leaves the card's `ranges`
- `comparison_table(om, comparisons) -> pandas.DataFrame` — one row per test, for a table or a CSV file
- `read_recorded_shot(om, test) -> RecordedShot` — the test as a plan describes a shot (same attribute names as `Shot`; `response` is the measurement with all three bar pulses)

Catalog:
- `flow_stress(om, material_uri, run=None, reference=None) -> (MaterialProperties, StressSource)` — a run's card, or without one the power law of `reference`, with the material values it needs
- `bar_family` — the material and diameter striker and bar must share
- `read_bar`, `read_material`, `read_yield_strength`, `material_of`, `read_si` — raise `MissingCatalogValue` naming what is absent
- `card_law(run, material) -> FlowLaw` — a calibration run's card, any registry model
- `power_laws(om, material_uri) -> list[CatalogPowerLaw]` — `sigma_y + K * eps**n` from the catalog, one per reference that gives K and n, best-ranked value first (role, then source); each says where its yield strength came from
- `power_law(om, material_uri, reference=None) -> PowerLaw` — one of them (default: the first), for a material without a card; pair it with `read_material(..., heating=False)`, which needs no thermal values

## Usage

```python
import math

from dynamat.mechanical.shpb.planning import (
    LaunchHistory, compare_test, flow_stress, list_specimens, plan_shot,
    prepare_setup,
)
from dynamat.models.calibration.pinn.forward.inputs import SpecimenGeometry
from dynamat.ontology import OntologyManager
from dynamat.ontology.query.calibration_browse_queries import CalibrationBrowseQueries

om = OntologyManager()
history = LaunchHistory(om)
run = CalibrationBrowseQueries(om).list_runs_for_material("dyn:SS316")[0]
material, law = flow_stress(om, "dyn:SS316", run)

setup = prepare_setup(
    om, history,
    bar="dyn:IncidentBar_SC350_8ft_0375in",
    striker="dyn:StrikerBar_SC350_12in_0375in",
    shaper="dyn:PulseShaper_CU101_3mm_381um",
    specimen=SpecimenGeometry(height=6.35e-3, area=math.pi * (6.35e-3 / 2) ** 2),
    material=material, source=law,
)
shot = plan_shot(setup, "incident_stress", 500e6)
print(shot.velocity, om.domain_queries.convert_si_to_unit(shot.pressure, "unit:PSI"))

tests = history.tests([s.uri for s in list_specimens(om, "dyn:SS316")])
result = compare_test(om, history, tests[-1], material, law)
print(result.strain_error("from_pressure"), result.skipped)
```

## Dependencies

**Upstream** (imports from):
- `dynamat.models.calibration.pinn.forward` — `shpb_predict` and its input dataclasses
- `dynamat.models.constitutive` — `FlowLaw`, `StressSource`, the model registry
- `dynamat.ontology.consensus.measured_tests` — `MeasuredTestIndex`, the record reader shared with the consensus
- `dynamat.ontology.manager` — `get_instance_index`, the specimen index shared with the other tabs
- `numpy`, `scipy.optimize`, `pandas`, `rdflib`

**Downstream** (imported by):
- `dynamat.gui.widgets.analysis.shot_predictor` — the Shot Predictor tab

## Notes / Gotchas

- **Velocity comes from the pulse, not the laser.** The gate's `dyn:hasStrikerVelocity` depends on its distance from the bar end, which early records do not hold. The plateau strain gives `V = 2 c * plateau` (`core/incident_pulse.py`), which an analysed test also states in its record (a `dyn:DeterminedValue`); the planner measures it from the processed signals, with the ramps.
- **A closed momentum trap takes a third of the pulse.** The records show it (see `core/incident_pulse.py`), and `LaunchHistory` corrects for it. A plan for a closed trap must set `ShotSetup.pulse_share = trap_share(trap)`; the default is a trap with a gap, or none.
- **A recorded travel is not exact enough to tell whether a trap closed.** One in five recorded gaps is a little wider than the whole travel measured on its pulse (median 0.94 times it, 5 % of them above 1.05), within what gauge calibration, wave speed and the window's ends allow; so nothing warns about it. Six records hold gaps far from their pulse's travel: DYNML_A356_0006-0009 hold 0.15 mm (their neighbours 1.50; the pulses moved the bar end 1.7 mm), ELASTIC_SHPB_20260410_0002 holds 10 mm (2.4 mm moved) and DYNML_A356_0027 1.35 mm (0.82 mm moved). Measured 2026-12-10.
- **The launch curve follows the gun.** `P0` comes from the whole family, the scale from the striker's last 20 shots. To compare a recorded test with its prediction, pass `on=<test date>` and leave the test out of `family`: SS316 tests from 2025 predicted with today's gun read 6 % slow and 16 % low in peak strain, with the gun of their date 0.4 % and 2 %.
- **Accuracy on SS316** (25 tests, each predicted from its pressure alone with itself left out, medians): velocity -0.4 %, peak true strain -1.7 % (typical error 7 %), peak true stress +2.0 % (typical error 4 %) with the JC ensemble card; the ZA card is the same within 1 %. Measured 2026-12-08. The card was calibrated on most of these tests (not 0001, 0028, 0036, 0039-0041), so this mostly checks the launch curve, the pulse and the solver, not the card.
- **Below a card's rates the plan asks for too little pressure.** Every SS316 calibration is trained on 965-3064 /s. The three gentle tests below that (0028, 0001, 0036: 450-760 /s, 7-14 % true strain) are 12-24 % stronger than the Ensemble 004 card along their own trajectory, and predicted from their pressure they strain 43-58 % more than they did. Its network, read inside its box, does little better (strain 42-55 % high). Measured 2026-12-10. The card's range check does not flag them: the stored strain-rate range is the pooled envelope of every in-window sample (218-4743 /s on Ensemble 004, the ramps included), so it catches a plan far from the tests (10 m/s, 60 m/s), not the thinly sampled band below the tests' sustained rates. The bounds-card prompt before training is the check that sees that band (it measures the gentlest test's sustained rate).
- **A card is asked only what it was trained on (2026-12-27).** Given a run's card (or the network behind it), `ShotSetup.ranges` and `compare_test(..., ranges=)` take the strain, strain-rate and T* ranges the card applies over (`CalibrationRunSummary.applicability`). A plan whose predicted response leaves them, and a recorded test whose measurement does, says so in a warning that names the quantity, the value reached, the share of the loading window and the range. One tolerance for every consumer (`models/calibration/io/applicability.py`: 10 % of the range's width past it, the rate in log10; more than 5 % of the window out). The window is the calibration loader's (`CalibrationExperimentLoader.loading_window_mask`) while the specimen flows (`flowing`): a planned pulse's `t = 0` is the foot of its rise, so without the flowing mask every SS316 plan warned of the rates it passed on the way up. A recorded test's T* is the loader's, from the file's `adiabatic_temp_rise_1w` (`CalibrationExperimentLoader.homologous_temperature_rise`); a file without it leaves T* unchecked. With the SS316 Ensemble 004 card's ranges (218-4743 /s), plans at 15-35 m/s are quiet; 10 m/s warns of its low rates, 45 m/s of its strain, 60 m/s of all three.
- **A card needs its reference strain rate.** `card_law` refuses one without; a guess of 1 /s reads the SS316 JC card 50 % high.
- **The power law has no rate or temperature effect.** With quasi-static values it predicts too little stress and too much strain at SHPB rates. Use a card where one exists, and otherwise compare it with the material's recorded tests before relying on a strain. Ti-6Al-4V (Meyer & Kleponis K and n, catalog yield strength 828 MPa) reads 30 % low against its 28 tests (median while flowing; with their own A 28 %, with their rate term too 22 %): this lot flows at 1400-1500 MPa. Measured 2026-12-10.
- **A power law is one reference's values.** The other readers take each property's best-ranked value on its own, which could pair one paper's K with another's n. `power_laws` groups the three by `dc:bibliographicCitation` (the `dc:source` without one; text after a semicolon is a note on one value, such as its range); K and n must share a reference, and a reference without a yield strength takes the material's best-ranked one and says so. On 2026-12-10 the nine catalog materials hold one set each; six take their yield strength from another reference.
- **Cost.** The first `family` call of a session reads every test record and its signal (5 to 20 s on 390 tests), later ones 0.2 s. A plan takes 0.3 s, a strain target 1.5 s, with a card; a network as the source is about 30 times slower.

## See Also

- [`../README.md`](../README.md) — the SHPB toolkit.
- `src/dynamat/models/calibration/pinn/forward/` — the solver.
- `src/dynamat/models/constitutive/README.md` — stress sources and the model registry.
- `src/dynamat/ontology/consensus/README.md` — the shared record reader.
