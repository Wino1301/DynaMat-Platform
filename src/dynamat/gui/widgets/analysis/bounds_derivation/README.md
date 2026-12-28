# bounds_derivation — GUI activity for authoring parameter-bounds cards

Landing table of versioned bounds cards plus the four-page wizard that derives a new one.

## Role in the Platform

The GUI face of `dynamat.models.calibration.bounds`. Where the calibration wizard *consumes* a bounds card to constrain a fit, this activity *authors* one: it runs a free (box-less) reference fit over a DQV-gated dataset, proposes a corridor per parameter as `center ± k·σ`, lets the operator edit each edge, and writes a versioned card plus its `dyn:BoundsDerivationActivity`.

It is its own main-window activity, reached through the ribbon's Calibration submenu (Material Bounds entry) beside the model-calibration wizard — see `MainWindow._show_bounds_derivation_activity`. Pages 1-2 of the wizard are mode-gated reuse of the calibration wizard's setup and exploration pages, so the two workflows share one dataset-loading path and cannot drift on what "the same dataset" means.

## Ontology Terms Used

Classes:
- `dyn:JCParameterBounds` / `dyn:ZAParameterBounds` — the cards this activity writes
- `dyn:BoundsDerivationActivity` — the activity recorded per derivation
- `dyn:CalibrationConfig` — the window-settings form on the setup page

Properties:
- `dyn:hasReferenceStrainRate` — the rate the authored card anchors at
- `dyn:hasProposalSigmaMultiplier` — the `k` in `center ± k·σ`
- `dyn:hasSurfaceTstarRef` — informational reference `T*` carried onto the card; a calibration run consuming the card slices its OOD surfaces there unless the run pins its own (`dynamat.ontology.query.resolve_surface_tstar_ref`)
- `dyn:supersededBy` — written onto the predecessor card when the export page's opt-out checkbox is left checked

## Public API

Classes:
- `BoundsDerivationWidget` — the activity widget: landing table stacked with the wizard; `derive_on(selection, card=None)` opens a derivation on a calibration wizard's tests (from `MainWindow.open_bounds_derivation`)

Everything else is internal to the activity. `BoundsDerivationWizard`, `BoundsLandingPage`, `BoundsState`, and `BoundsFitWorker` are importable from their modules but are not re-exported. `BoundsDerivationWizard(..., revise_card=None, selection=None)`: a `TestSelection` replaces the revised card's tests with a calibration wizard's.

## Usage

```python
from dynamat.gui.widgets.analysis.bounds_derivation import BoundsDerivationWidget

# Instantiated by MainWindow._show_bounds_derivation_activity; the widget
# owns its own landing/wizard stack.  main_window is optional and only
# used to route activity switches back to the shell.
widget = BoundsDerivationWidget(ontology_manager, main_window=main_window)
widget.refresh()   # re-scan calibration/<slug>/bounds/ and repopulate the table
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.models.calibration.bounds` — `run_unbounded_fit`, `cluster_bootstrap_sigma`, `propose_corridors`, `write_bounds_derivation`
  - `dynamat.ontology.query.bounds_card_index` — card discovery for the landing table
  - `dynamat.gui.widgets.analysis.strength_model_calibration` — `CalibrationState` (subclassed by `BoundsState`) and the two reused pages
- **Downstream** (what imports this module):
  - `dynamat.gui.main_window` — mounts the activity from the ribbon

## Notes / Gotchas

- **The landing table shows superseded and deprecated cards too.** The chain is the point — a card any past run references must keep resolving forever, so cards are superseded, never deleted. `runs_referencing_card` is the deletion guard behind that rule.
- **`BoundsState` inherits the calibration run fields and leaves them at defaults.** A derivation is not a calibration run; `method_uri`, `training_result` and friends stay unset so the shared setup/exploration pages can read the fields they expect without the export path mistaking a derivation for a run.
- **The fit runs in a worker thread because the bootstrap is slow** — roughly 70 s for 40 replicates on the 22-test SS316 campaign, a seconds-per-replicate LM refit loop.
- **A calibration can send its tests here (2026-12-27).** When the tests a calibration is about to train on reach past the span its bounds card was derived over, its prompt's recommended button opens this activity on those tests: `MainWindow.open_bounds_derivation(selection, card)` switches here and calls `derive_on`, and the wizard seeds from the card (predecessor, reference rate, T* slice, bootstrap settings), then from the selection (batches, exclusions, trust-card filters, window settings, model family), which wins. A derivation already open is shown as it is, not replaced. The calibration activity is cached, so its session waits.
- **`m` defaults to held.** It is unidentifiable from adiabatic SHPB data; held parameters take their corridor from the predecessor card as `carried_over` provenance, or are flagged for manual entry when there is no predecessor.  The predecessor is kept with the checksum of its values as read (`BoundsState.predecessor_digest`, 2026-12-28): a revised card's and the newest folder card's `BoundsCardSummary.value_digest`, a material's catalog card's `ParameterBounds.value_digest`; a class fallback seeds the numbers but is no predecessor.  The export page hands both to `write_bounds_derivation`, which records them on the activity.

## See Also

- `src/dynamat/models/calibration/bounds/README.md`
- `src/dynamat/gui/widgets/analysis/strength_model_calibration/README.md`
