# bounds_derivation.pages — the four wizard pages

Setup, exploration, unbounded fit, and export — the derivation flow from filters to a written card.

## Role in the Platform

Holds the page classes `BoundsDerivationWizard` assembles. Pages 1-2 subclass the calibration wizard's equivalents rather than reimplementing them, so both workflows load a dataset through one code path; pages 3-4 are native to bounds authoring and have no calibration counterpart.

The split matters for provenance: the card records the dataset envelope that pages 1-2 selected, so any divergence between the two wizards' filtering would make a card's recorded envelope a claim about a dataset the calibration run never saw.

## Ontology Terms Used

Classes:
- `dyn:CalibrationConfig` — the window-settings form on the setup page

Properties:
- `dyn:hasProposalSigmaMultiplier` — set on the fit page, written by the export page
- `dyn:supersededBy` — amended onto the predecessor by the export page
- `dyn:hasCorridorProvenanceFlag` — marks corridors carried over from a predecessor for held parameters

## Public API

Classes:
- `BoundsSetupPage` — Page 1; `DQVSetupPage` minus the Parameter Bounds preview group
- `BoundsExplorationPage` — Page 2; `DatasetExplorationPage` verbatim
- `UnboundedFitPage` — Page 3; model family, reference rate, held parameters, bootstrap settings, and the corridor proposal table
- `BoundsExportPage` — Page 4; assembled-card summary and the validate-then-write action

## Usage

```python
from dynamat.gui.widgets.analysis.bounds_derivation.pages import (
    BoundsSetupPage, BoundsExplorationPage, UnboundedFitPage, BoundsExportPage,
)

# Added in order by BoundsDerivationWizard; every page takes the same
# (state, ontology_manager, qudt_manager) triple and reads/writes the
# shared BoundsState the wizard owns.
args = (state, ontology_manager, qudt_manager)
wizard.addPage(BoundsSetupPage(*args))
wizard.addPage(BoundsExplorationPage(*args))
wizard.addPage(UnboundedFitPage(*args))
wizard.addPage(BoundsExportPage(*args))
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.gui.widgets.analysis.strength_model_calibration.pages` — `DQVSetupPage`, `DatasetExplorationPage`, `BaseWizardPage`
  - `dynamat.models.calibration.bounds` — the engine and writer the fit and export pages drive
  - `..workers` — `BoundsFitWorker`, owned by the fit page
- **Downstream** (what imports this module):
  - `..derivation_wizard` — assembles the four pages into the flow

## Notes / Gotchas

- **The setup page drops the Parameter Bounds preview on purpose.** This workflow authors the corridor rather than consuming one, so showing the currently-active card there would invite reading it as an input.
- **`UnboundedFitPage.initializePage` loads defaults once.** The `_defaults_loaded` guard is what makes stepping back from Export non-destructive — re-entry leaves the operator's corridor edits alone.
- **A fit belongs to the dataset it ran on** (`BoundsState.fit_dataset`). A new load or an Include toggle replaces `state.dataset`; `fit_is_stale()` then blocks Next, and the page keeps the old fit's own tables and plot on screen, marked, instead of drawing it over the new data.
- **The fit overlay shows the loading window only**, observed and fitted curves both (`w_point > 0`). Until 2026-12-15 it drew whole records, with the model extrapolated over them, which read as a fit that ignored the window.
- **Finish is gated on a successful write.** Leaving without writing is what Cancel is for; the export page validates the corridor set before touching disk, and `write_bounds_derivation` validates again on its own.
- **The exploration page keeps the adiabatic and loading-window tabs** even though a derivation does not train: the `T*` envelope recorded on the card comes from the same in-window data those views visualise.

## See Also

- `src/dynamat/gui/widgets/analysis/bounds_derivation/README.md`
- `src/dynamat/models/calibration/bounds/README.md`
