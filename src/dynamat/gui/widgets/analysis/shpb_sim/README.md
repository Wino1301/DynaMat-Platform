# FEA Batch Runner (shpb_sim widget)

GUI activity for assembling and solving SHPB LS-DYNA simulations across specimens.

## Role in the Platform

The top-level ribbon activity (sibling of Calibration, Shot Predictor,
Visualize, and Inspect) that turns a calibrated material model into LS-DYNA
SHPB simulations. It picks specimens — every one on disk, or the members of a
manufacturing batch — verdicts each one's sim-readiness (mesh boundary sets,
an active calibration card, a processed CSV with the incident velocity), and assembles +
solves the selected ones through `dynamat.mechanical.shpb.sim` off the UI
thread. Completed runs are overlaid against the experimental true
stress-strain curve so the user can see which mesh model best matches the
test. This package is the Qt front end only; all simulation mechanics live in
`mechanical/shpb/sim`, and the data layer here (`readiness_rows`,
`comparison_curves`) is deliberately Qt-free so the readiness and
curve-loading logic stay unit-testable without a `QApplication`.

## Ontology Terms Used

- `dyn:hasSpecimenBatchID` — groups specimens into the manufacturing batch the runner can scope to
- `dyn:hasSimulation` — links a specimen to its completed `SimRun` bundles
- `dyn:TrueStress` / `dyn:TrueStrain` — the stress-strain series overlaid in the comparison plot
- `prov:used` — read from a `SimRun` bundle to label each simulated curve by the mesh model it solved (the object whose local name ends `_Model_NNN`; the mesh's k-file node, also used, ends `_KFile`)

## Public API

Classes:
- `FEABatchRunnerWidget` — the activity widget (lazy-imported; importing the data layer does not pull PyQt6)
- `ReadinessRow` — flat per-specimen readiness record (mesh / card / processed-CSV flags + blocking verdict, and `range_warnings` where the deck leaves its card's ranges)
- `ComparisonCurves` — experiment + simulation true stress-strain curves for one specimen

Functions:
- `build_readiness_rows(...)` — build one `ReadinessRow` per specimen in scope
- `list_specimen_ids(...)` — enumerate specimen IDs (all, or a batch's members)
- `load_comparison_curves(...)` — load a specimen's experimental + every completed simulated sigma-epsilon curve

## Usage

```python
# Qt-free data layer — no QApplication needed
from dynamat.gui.widgets.analysis.shpb_sim import (
    build_readiness_rows,
    list_specimen_ids,
    load_comparison_curves,
)

ids = list_specimen_ids(batch_id=None)          # every specimen on disk
rows = build_readiness_rows(ids)                 # readiness verdict per specimen
ready = [r for r in rows if not r.blocking_issue]

curves = load_comparison_curves(ready[0].specimen_id)   # experiment vs. each sim model

# The Qt widget (pulls PyQt6 on first attribute access):
from dynamat.gui.widgets.analysis.shpb_sim import FEABatchRunnerWidget
```

## Dependencies

- **Upstream** (what this package imports from):
  - `dynamat.mechanical.shpb.sim` — `resolve_specimen_sim_inputs`, `run_batch` (the actual readiness verdict + solve)
  - `dynamat.config.Config` — machine-local LS-DYNA solver settings (`set_solver_settings`)
  - `dynamat.ontology.manager.OntologyManager` + `core.namespace_manager` — specimen/batch discovery, URI resolution
  - `dynamat.gui.parsers` (`simulation_writer`) — `SimRun` bundle reads
  - `dynamat.gui.widgets.plotting.plot_widget_factory`, `dynamat.gui.sync_ui` — plot panel + hub-push after a run
- **Downstream** (what imports this package):
  - `dynamat.gui.main_window` — wires `FEABatchRunnerWidget` into the `fea-batch` activity

## Notes / Gotchas

- **Qt-free data layer.** `readiness_rows` and `comparison_curves` import no PyQt6 — only the widget and worker do. `__init__.py` lazy-imports `FEABatchRunnerWidget` via `__getattr__` so importing the data layer (e.g. in tests) never pulls Qt.
- **The Card column names the calibration, it does not just flag one.** `ReadinessRow.card_run_name` carries the active card's run folder (e.g. `PINN_SS316_003`), rendered next to the check mark and repeated in the cell tooltip. A deck is only as trustworthy as whichever card was last promoted, and this activity deliberately has no card selector — promotion is a user decision made in the Calibration wizard's Model Browser (Set Active), so a specimen with no card here is fixed there, not worked around with a dropdown.
- **A deck past its card's ranges is ready, in amber (2026-12-27).** When the specimen's loading signal leaves the active card's strain, strain-rate or T* ranges (`mechanical/shpb/sim/applicability.py`), the verdict reads "Ready, outside the card's ranges" in amber, its tooltip says which and by how much, and the deck's `$` header repeats it. It does not stop the run: the user decides.
- **A simulated curve exists only for a Completed run.** `load_comparison_curves` reads `{id}_SimRun_NNN/processed/*_stress_strain.csv`, which `mechanical/shpb/sim.postprocess` writes only on success — Failed/partial runs contribute no curve.
- **Curve labels are adaptive, and cover two dimensions.** A `SimRun` carries two identities under `prov:used`: the mesh model (numerics) and the calibration card (physics). Two methods (PINN, Fit) times two constitutive models (JC, ZA) put four physically distinct curves under one mesh, which a mesh-only label collapsed into four identical legend entries. `_assign_labels` prints only what *varies* across the overlay — a mesh sweep on one card still reads `Mesh-A` / `Mesh-B` exactly as before, a card comparison on one mesh reads `JC-PINN 003` / `ZA-Fit 001`, and only when both vary does a label carry both parts (`JC-PINN 003 · Mesh-A`). A lone curve is named by its card, since that says what physics was solved. Re-solves of the same (card, mesh) pair are disambiguated with the SimRun sequence (`… #002`), so no two legend entries ever read alike. `SimCurve.card_label` / `.mesh_label` keep the unabridged identity, which the context-dependent `label` may omit. Mesh labels are still live-looked-up from the model node's `rdfs:label`, so a rename reflects on existing legends; card labels come from the run name inside the card URI via `calibration.io.run_names`.
- **Solves run off the UI thread.** `SimRunWorker` runs `run_batch` in a `QThread`; `run_batch` already isolates per-specimen failures, so the worker only fails on an unexpected error in the batch loop itself.
- **Solver settings are machine-local.** `SolverSettingsDialog` edits `Config` (`paths.json`), never the data tree — the LS-DYNA executable + core/memory allocation travel with the machine, not the project.

## See Also

- `src/dynamat/mechanical/shpb/sim/README.md` — the simulation backend (resolver, runner, postprocess)
- `src/dynamat/gui/widgets/analysis/shot_predictor/README.md` — sibling activity: shots planned and compared without a mesh
- `src/dynamat/gui/parsers/README.md` — `SimRun` bundle writer/reader
