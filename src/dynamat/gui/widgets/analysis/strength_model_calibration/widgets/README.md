# Shared Wizard Widgets

Reusable Qt widgets shared across calibration-wizard pages — the per-model browser table for ensemble runs, and the Page 0 launcher's cross-run comparison panel.

## Role in the Platform

Holds widgets used by more than one page in the Strength-Model Calibration Wizard.  Created in commit `c353e2e` (2026-05-21) when the per-model selection table was lifted out of Page 7 (Model Evolution) so Pages 4 / 5 / 7 / 9 / 10 / 11 could each host the same table on their left panel without duplicating population + highlighting logic.

Single-seed runs do not use anything in this package — consumer pages gate on `CalibrationState.is_ensemble()` and skip instantiating widgets here.

## Ontology Terms Used

None directly.  Widgets read in-memory `CalibrationState` / `EnsembleResult` / `EnsembleAssessmentResult` dataclasses; no RDF write paths cross this package.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `ModelBrowserWidget(state, parent=None)` | class | Per-model selection table; prepends an "Ensemble (median)" row on ensemble runs.  Emits `model_selected(object)` on row click — payload is either an `int` seed index or the `SELECTED_MODEL_ENSEMBLE` sentinel. |
| `model_browser_widget.TABLE_COLUMNS` | constant | `((header, key), …)` schema describing the 9-column model table (Model label + 5 JC params + 3 assessment medians). |
| `CalibrationBrowsePanel(query_fn, parent=None)` | class | Page 0 launcher's cross-run comparison table + detail pane.  Emits `run_selected(CalibrationRunSummary)` on row change and `selection_changed()` on any change to the selected set (Merge and Delete read the latter via `selected_summaries()`). |
| `CalibrationRunSummary` | dataclass | Frozen per-run row: identity, model (`model_key` / `model_label`), `jc_params` + `param_uncertainty` + `param_units`, `metrics` + `metric_basis`, the card / activity URIs the toolbar acts on, the card's checksum (`card_digest`) and the ranges it applies over (`applicability`, `ApplicabilityRanges` or `None`; read by the Shot Predictor and the FEA Batch Runner). |
| `calibration_browse_panel.TABLE_COLUMNS` | constant | `((header, sort_hint), …)` schema for the 15-column run table.  **Model-agnostic** — no per-model parameter columns. |
| `calibration_browse_panel.METRIC_COLUMNS` | constant | `((header, metric key, format spec), …)` for the six DQV fit metrics, spliced into `TABLE_COLUMNS` so the two cannot drift. |
| `BASIS_NN_SURFACE` / `BASIS_MODEL` | constant | The two Basis-column values. |

`ModelBrowserWidget` also exposes `populate()`, `current_model_id()`, `select_ensemble()`, `select_seed(int)`, `set_auto_height(max_rows=12)`, and `clear()` for programmatic control by consumer pages.  `CalibrationBrowsePanel` exposes `set_material(uri)`, `current_summary()`, and `selected_summaries()`.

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
- **`set_auto_height()` is opt-in, and only right in a scrolled column.** By default the browser table is elastic — it takes whatever height its layout gives it and scrolls internally, which is what the five pages with a plain `QVBoxLayout` left panel want. Page 4's left panel is a `QScrollArea`, and there an elastic table competes with the parameter card and the loss trajectory for the same pixels; all three ended up as two-row peepholes. Calling `set_auto_height()` fixes the table to its row count via `_table_items.fit_table_height` (re-applied on every `populate()` / `clear()`, since the height is a snapshot of the row count) and caps at `DEFAULT_AUTO_HEIGHT_ROWS = 12` so an unusually large cohort gets its scrollbar back rather than pushing everything below it off the page.
- **Sorting intentionally disabled.** Row order is semantic (ensemble row first, then seeds in populate-time order) and the parallel `_row_to_model_id` list keys off that order; user-triggered sorting would desync the two without a hidden-data-role workaround.
- **CCC highlights exclude the ensemble row.**  Ranking iterates per-seed rows only; the aggregate gets its own subtle blue tint via `_style_ensemble_row` so the user can tell at a glance which row is which.
- **`CalibrationBrowsePanel`'s run table is model-agnostic by construction (2026-08-10).** A material's cohort now spans two constitutive models × two calibration methods, so the table cannot key off any one model's parameter names.  It previously carried five JC columns (`A`/`B`/`n`/`C`/`m`) that were em-dashes on every Zerilli-Armstrong row.  Those moved into the detail pane's per-run parameter table — where the row labels come from the run's own `param_map`, so a ZA run lists `C1…C5 / m` — and the freed columns now carry the six DQV fit metrics every card writes: RMSE / NRMSE / CCC / Bias / Max err / rho_e.  Format specs are shared with `../pages/_metric_table.py` so a number reads the same on the launcher and inside the wizard.
- **The Basis column is what makes the metric comparison honest.**  All three run flavours write the same six metrics against different predictors: a PINN single-seed card scores its trained **NN surface** (`ModelAssessor.assess`), while a SimplifiedFit card and an ensemble consensus card score the **analytic model** (`assess_consensus`).  A PINN row's CCC therefore flatters the analytic parameters that run actually ships.  `CalibrationBrowseQueries` resolves the basis from method + run type; the panel renders it as a column and repeats the caveat in every metric header's tooltip.  Compare within a basis first.
- **The ensemble row's CCC is the consensus card's own, not a median of seeds.**  Until 2026-08-10 the query walked `prov:hadMember` to the seed cards and took the median `dyn:CCCMetric`, on the (by then stale) premise that ensemble cards carried no `CCCMetric`.  They do — `EnsembleTTLWriter` writes all six from `assess_consensus` — so the ensemble row reported a different quantity from its own five other metrics.  Both the cohort-median helper and the median-seed log resolver were deleted with the thumbnail; every card flavour is now read through one `_read_dqv_metrics` call.
- **Detail pane shows parameters, not a loss thumbnail.**  The 3×2-inch matplotlib epoch-loss canvas that occupied the pane until 2026-08-10 answered "did training converge", which Page 4's Loss Curves answers in far more detail.  What the launcher could not answer was "what parameters does this run ship" — the question the run table's model-specific columns used to cover.  Removing it also drops the panel's matplotlib import.
- **Lazy `EnsembleAssessor`.**  `_collect_ensemble_models` reads `state.get_ensemble_assessment()` which runs `EnsembleAssessor.assess` once per training session and caches the result on `state.ensemble_assessment` — shared across every page that uses the widget.

## See Also

- `../pages/README.md` — page-level details; the "Ensemble model selection" Notes bullet documents the full selection-state contract.
- `../state/README.md` — `CalibrationState` field reference; covers `selected_model_id`, `ensemble_assessment`, `get_ensemble_assessment`, `is_ensemble_row_selected`, `active_seed_index`.
- `../../../../models/calibration/pinn/assessment/README.md` — `EnsembleAssessor` (the cross-seed median + IQR aggregator the ensemble row's metric cells are sourced from).
