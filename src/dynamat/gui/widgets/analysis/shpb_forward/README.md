# SHPB Forward Solver (shpb_forward)

Standalone ribbon activity driving the PINN Level-2 SHPB forward solver.

## Role in the Platform

A top-level ribbon activity (sibling of Calibration, FEA Batch Runner,
Visualize, and Inspect) that predicts a full SHPB experiment from a saved
PINN calibration — the incident, reflected, and transmitted bar pulses —
via the Level-2 forward solver `dynamat.models.calibration.pinn.forward.solver.shpb_predict`.
It mirrors notebook `JC_PINN_Evaluation.ipynb` Section 8.2 as an interactive
tab: pick a saved calibration run, select one of its tests, and Compute. Unlike
the calibration wizard's Level-1 forward pages (which read a live
`CalibrationState`), this tab is self-contained — it reconstructs the state
from an on-disk run via `CalibrationState.from_run_folder`, reusing the
calibration wizard's browse panel for run selection. Bar/striker/specimen
parameters are seeded from the ontology and stay editable so the user can run
what-ifs (e.g. change striker velocity before a test). This package is the Qt
front end; the wave mechanics live in `models.calibration.pinn.forward`.

## Ontology Terms Used

- `dyn:Material`, `dyn:performedOn` — resolve the test's specimen + material
- `dyn:hasIncidentBar`, `dyn:hasStrikerBar` — the bar individuals whose properties seed the solve
- `dyn:hasWaveSpeed`, `dyn:hasElasticModulus`, `dyn:hasDensity`, `dyn:hasOriginalCrossSection` — bar mechanical properties
- `dyn:hasStrikerVelocity` — planning-mode incident-pulse parameter
- `dyn:hasOriginalLength`, `dyn:hasOriginalHeight`, `dyn:hasOriginalDiameter` — specimen geometry

## Public API

Classes:
- `ShpbForwardSolverWidget` — the activity widget (run picker, editable parameters, planning/measured modes, four output plots)
- `SHPBForwardWorker` — `QThread` wrapper running the two heavy `shpb_predict` solves off the GUI thread

## Usage

```python
from dynamat.gui.widgets.analysis.shpb_forward import ShpbForwardSolverWidget

# Constructed by the main window as the `shpb-forward` activity; needs an OntologyManager
widget = ShpbForwardSolverWidget(ontology_manager=om)
# User: pick a saved calibration run -> select a test -> Compute
# -> SHPBForwardWorker runs planning + measured solves -> sigma-eps / incident / strain-rate / reflected-transmitted plots
```

## Dependencies

- **Upstream** (what this package imports from):
  - `dynamat.models.calibration.pinn.forward.solver.shpb_predict` — the Level-2 forward solve
  - `dynamat.ontology.query` — bar/specimen property reads
  - `dynamat.gui.widgets.analysis.strength_model_calibration` — `CalibrationState.from_run_folder`, the browse panel, shared constants
  - `dynamat.gui.widgets.plotting` — the four output plots
- **Downstream** (what imports this package):
  - `dynamat.gui.main_window` — wires `ShpbForwardSolverWidget` into the `shpb-forward` activity

## Notes / Gotchas

- **Self-contained, not wizard-coupled.** The tab rebuilds a `CalibrationState` from an on-disk run folder; it does not share the calibration wizard's live state. This is what lets it run against any completed calibration without opening the wizard.
- **One Compute runs two solves.** Planning (`StrikerPulse`, synthetic trapezoidal incident pulse) and measured (`MeasuredPulse`, the real incident pulse from the processed CSV) run sequentially in the worker. Each issues ~10k NN queries inside scipy's adaptive-step RHS, so a Compute takes 10-20 s on CPU — hence the thread.
- **The measured solve ends at the test's response end (2026-12-10).**  The measured incident pulse is read whole (it is the loading); when the test records `dyn:hasResponseEndIndex`, the integration stops at that sample's time (`min(2L/c, t_end)`), so the comparison never extends past the response the operator kept.  The planning solve is unchanged.
- **No mid-solve cancellation.** `scipy.integrate.solve_ivp` runs an uninterruptible C loop; the worker can't be cancelled mid-solve. Two sequential solves don't justify a thread pool — the only goal is keeping them off the GUI thread.

## See Also

- `src/dynamat/models/calibration/pinn/forward/` — the Level-1 / Level-2 forward solvers
- `src/dynamat/gui/widgets/analysis/shpb_sim/README.md` — sibling FEA Batch Runner (LS-DYNA, not PINN)
- `notebooks/JC-PINN/JC_PINN_Evaluation.ipynb` — Section 8.2, the notebook this tab mirrors
