# Shot Predictor

Ribbon activity for planning SHPB shots and for checking how well recorded ones would have been predicted.

## Role in the Platform

A view of `dynamat.mechanical.shpb.planning`: the pages collect choices, run the planner on a worker thread and show what comes back. It replaces the Forward Solver tab, which needed a trained network, typed bar values and a known velocity.

Above both pages the user picks a **material** and its **flow stress**: a calibration run's card (Johnson-Cook, Zerilli-Armstrong, any later registry model; the active run first), the trained network behind the card (an ensemble's median member), or a catalog power law `σ = σy + K εⁿ`, one entry per reference that gives K and n (the line below names where each value came from).

**Plan a shot** starts from any one quantity and returns the others:

| Start from | Example question |
|---|---|
| Launch pressure, striker velocity | What response does 30 psi give with the 12 in striker? |
| Incident stress | Which pressure gives 500 MPa in the incident bar? |
| Applied specimen stress | The same on the specimen: incident stress × bar area / specimen area |
| Engineering or true strain | What does 10 % strain take? |
| Momentum trap gap | The trap is set 1.85 mm from the bar: which velocity and pressure close it as the pulse starts to fall? |

Every row also gives the **trap gap** (how far the pulse moves the incident bar's impact end before it starts to fall, the gap the lab sets), the **bar end travel** over the whole pulse (`V L / c`, the widest gap that still closes) and the gap the plan started from.

Each prediction is a row of a session table, beside the plots; the selected rows are plotted over each other. Nothing is saved.

**Load recorded test** (under the specimen) adds the chosen specimen's analysed test to the same table, measured the way a plan is described: launch pressure, velocity from the incident pulse, incident and applied stress, peak strain and stress, strain rate, the trap gap and bar end travel of the pulse that was fired, and the gap on record. The measurement stops at the test's response end (`dyn:hasResponseEndIndex`) when the operator set one; the velocity and the travel come from the whole incident pulse. Its curves are drawn wide and pale under the plans' lines, so a plan can be checked against the shot that was fired. The button is enabled only for a specimen with an analysed test.

**Recorded tests** lists the material's analysed tests and predicts them up to four ways (direct read, constant rate, full SHPB on the recorded pulse, full SHPB from the launch pressure alone). The table, beside the plots, shows each method's error, the line under it the campaign's medians, and it can be exported as CSV. The methods are described in `src/dynamat/mechanical/shpb/planning/README.md`.

## Ontology Terms Used

- `dyn:Material`, `dyn:IncidentBar`, `dyn:StrikerBar`, `dyn:PulseShaper`, `dyn:MomentumTrap` — the catalog entries offered
- `dyn:isExportControlled` — keeps the CSV of such a material out of the synced data tree
- `gui:hasDisplayName` — names a missing catalog value as the catalog editor does

Everything else is read by the planner; see its README.

## Public API

- `ShotPredictorWidget(ontology_manager, parent=None)`

Inside the package:
- `material_bar` — `MaterialBar`, and `FlowChoice`, the choice as a value a worker thread can resolve
- `plan_page.PlanPage`, `tests_page.TestsPage`
- `plots.PlotTabs`, `display` — units, names, error texts, table cells

## Usage

```python
from dynamat.gui.widgets.analysis.shot_predictor import ShotPredictorWidget
from dynamat.ontology import OntologyManager

widget = ShotPredictorWidget(OntologyManager())   # needs a QApplication
widget.show()
```

## Dependencies

- **Upstream**:
  - `dynamat.mechanical.shpb.planning` — all of the physics
  - `dynamat.ontology.query` — `CalibrationBrowseQueries` (runs), `export_control`
  - `dynamat.gui.widgets.plotting` — the plots
  - `dynamat.gui.widgets.base.tasks` — `TaskRunner`, the one worker thread the pages share
  - `..strength_model_calibration` — `NumericTableItem`, `network_checkpoint` (which network a run's card came from)
- **Downstream**: `dynamat.gui.main_window`

## Notes / Gotchas

- **One task at a time.** `TaskRunner` queues the reads and solves; a waiting task is replaced by a newer one of the same name. The first read of the recorded shots takes some seconds, later ones only read what changed.
- **Table rows carry their own data** (`UserRole` of the first cell). Sorting moves rows, so never index a list by row number.
- **A recorded row joins the selection; a new plan replaces it.** Loading a test keeps the plan in view beside it; loading it again selects its row instead of adding one. Plans and recorded tests share the row numbers, and so the colours.
- **Results belong to one flow stress.** "Recorded tests" drops them when the material, the run or the network option changes.
- **The trap gap needs the rise and fall times.** It moves with them, unlike the bar end travel. A plan cannot start from a gap with the fully engaged trap, which has none.
- **Rise and fall times** are refilled from the recorded shots when the striker or the shaper changes, and overwrite typed ones then. A shaper without a recorded shot leaves them at 0 for the user to enter.
- **The tab catches up when it is shown**: if another tab saved a catalog entry or a record meanwhile, lists and values are read again and the choices kept. Files changed outside the app (a sync, the command line) are seen at the next such save or restart, except the recorded shots, which are checked by file date at every read.
- **The power law has no strain-rate or temperature effect.** Compare it with recorded tests before relying on a strain.
- **A run's card says what it was trained over (2026-12-27).** The line under the flow-stress list names the card's strain, strain-rate and T* ranges, and `FlowChoice.ranges` carries them to both pages: a plan whose predicted response leaves them says so in its Notes, and so does each recorded test whose measurement does (the check is the planner's: `planning.shot.history_warnings`). The network behind a card is checked against the same ranges; it was trained on the same tests. A power law has no ranges and is not checked.
- **The trained network is about 30 times slower than the card.** It is the checkpoint the card was exported from (`export_snapshot`); an ensemble has none of its own and stands for its median member's. Least-squares fits have none. It is read inside its training box (`NetworkStress`), where it agrees with the card within a few percent, so it does not help where the card has no data: see "Below a card's rates" in the planner's README.

## See Also

- `src/dynamat/mechanical/shpb/planning/README.md` — the planner, its methods and limits
- `src/dynamat/gui/widgets/analysis/shpb_sim/README.md` — full LS-DYNA simulations of recorded specimens
