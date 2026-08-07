# Shared Wizard Widgets

Reusable Qt widgets shared across calibration-wizard pages — currently the model-browser table for ensemble runs.

## Role in the Platform

Holds widgets used by more than one page in the Strength-Model Calibration Wizard.  Created in commit `c353e2e` (2026-05-21) when the per-model selection table was lifted out of Page 7 (Model Evolution) so Pages 4 / 5 / 7 / 9 / 10 / 11 could each host the same table on their left panel without duplicating population + highlighting logic.

Single-seed runs do not use anything in this package — consumer pages gate on `CalibrationState.is_ensemble()` and skip instantiating widgets here.

## Ontology Terms Used

None directly.  Widgets read in-memory `CalibrationState` / `EnsembleResult` / `EnsembleAssessmentResult` dataclasses; no RDF write paths cross this package.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `ModelBrowserWidget(state, parent=None)` | class | Per-model selection table; prepends an "Ensemble (median)" row on ensemble runs.  Emits `model_selected(object)` on row click — payload is either an `int` seed index or the `SELECTED_MODEL_ENSEMBLE` sentinel. |
| `CalibrationBrowsePanel(query_fn, parent=None)` | class | Launcher-page run table + TTL/log detail pane.  Extended (Shift/Ctrl-click) row selection: `run_selected(CalibrationRunSummary)` follows the current row for the single-run actions (Load / Fork / Continue / Delete), `selection_changed(list)` carries the full multi-selection in visual order for Build Ensemble.  Rows map to summaries through a column-0 UserRole index, so both survive header sorts. |
| `TABLE_COLUMNS` | constant | `((header, key), …)` schema describing the 9-column model table (Model label + 5 JC params + 3 assessment medians). |

`ModelBrowserWidget` also exposes `populate()`, `current_model_id()`, `select_ensemble()`, `select_seed(int)`, and `clear()` for programmatic control by consumer pages.

## Usage

```python
from dynamat.gui.widgets.analysis.strength_model_calibration.widgets import (
    ModelBrowserWidget,
)

class SomePage(BaseWizardPage):
    def _setup_ui(self) -> None:
        # ...
        self._browser = ModelBrowserWidget(self.state)
        self._browser.model_selected.connect(self._on_model_selected)
        # Wrap in a group box on the left panel.
        ...

    def _on_page_ready(self) -> None:
        if self.state.is_ensemble():
            # populate() auto-selects the Ensemble (median) row,
            # which fires model_selected once → triggers re-render.
            self._browser.populate()
```

The widget writes the user's selection to `state.selected_model_id`, which consumer pages read via `state.is_ensemble_row_selected()` and `state.active_seed_index()` (defined on `CalibrationState`).

## Dependencies

**Upstream**:
- `..state.calibration_state.{CalibrationState, SELECTED_MODEL_ENSEMBLE}` — selection sentinel + state contract.
- `PyQt6` — `QTableWidget`, `QWidget`, `pyqtSignal`, brush / font primitives for the ensemble-row tint + CCC ranking highlights.

**Downstream consumers**:
- `..pages.evaluation_page` (Page 4) — model browser on the left panel; selection drives `_refresh_all_views`.
- `..pages.model_assessor_page` (Page 5) — selection drives per-test table + 3 fit-quality plots.
- `..pages.model_browser_page` (Page 7) — selection drives the 4-checkpoint progression view.
- `..pages.ood_surfaces_page` (Page 9) — selection drives the artefact-directory swap for the 4 surface CSVs.
- `..pages.forward_predictions_page` (Page 10) — selection drives `_resolve_network` for the synthetic-rate ODE solve.
- `..pages.forward_validation_page` (Page 11) — selection drives `_resolve_network` for the per-test ODE solve and wipes the per-test prediction cache on row change.

## Notes / Gotchas

- **Ensemble-only.** Consumer pages gate on `state.is_ensemble()` before instantiating; defensive single-seed fallback in `_collect_single_seed_models` exists but is dead code in practice.
- **Sorting intentionally disabled.** Row order is semantic (ensemble row first, then seeds in populate-time order) and the parallel `_row_to_model_id` list keys off that order; user-triggered sorting would desync the two without a hidden-data-role workaround.
- **CCC highlights exclude the ensemble row.**  Ranking iterates per-seed rows only; the aggregate gets its own subtle blue tint via `_style_ensemble_row` so the user can tell at a glance which row is which.
- **Lazy `EnsembleAssessor`.**  `_collect_ensemble_models` reads `state.get_ensemble_assessment()` which runs `EnsembleAssessor.assess` once per training session and caches the result on `state.ensemble_assessment` — shared across every page that uses the widget.

## See Also

- `../pages/README.md` — page-level details; the "Ensemble model selection" Notes bullet documents the full selection-state contract.
- `../state/README.md` — `CalibrationState` field reference; covers `selected_model_id`, `ensemble_assessment`, `get_ensemble_assessment`, `is_ensemble_row_selected`, `active_seed_index`.
- `../../../../models/calibration/pinn/assessment/README.md` — `EnsembleAssessor` (the cross-seed median + IQR aggregator the ensemble row's metric cells are sourced from).
