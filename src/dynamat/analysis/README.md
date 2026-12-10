# dynamat.analysis

Material-agnostic statistical reductions shared across the platform.

## Role in the Platform

Hosts the platform's reusable, dependency-light analysis reductions — the kind
that operate on plain arrays/DataFrames and so must not drag in Qt or the
ontology. Currently this is `aggregate`, the ragged-curve population reducer:
given several measured or simulated curves of one material that share an
abscissa quantity but are sampled on different grids (e.g. SHPB stress-strain
repeats), it interpolates them onto a common grid, trims outliers per point,
and returns a smoothed median/mean curve plus a spread band. The Visualize
tab's "Aggregate" overlay and the calibration wizard's residual overlay both
consume it, and analysis notebooks call it directly. Keeping the package free
of Qt and ontology dependencies is deliberate — the reductions stay usable
from any context, including a bare notebook.

## Ontology Terms Used

None. The package operates on plain `numpy` arrays / pandas DataFrames;
column-to-unit resolution and axis labelling are the caller's concern.

## Public API

Classes:
- `AggregateResult` — reduced curve (grid, median/mean, spread band, per-point surviving-run count `n_eff`)

Functions:
- `aggregate_by_interp(...)` — interpolate a population of ragged X-Y curves onto a shared grid and reduce to median/mean + band
- `interp_runs_onto_grid(...)` — the interpolation step alone (ragged runs -> common grid)
- `gating_mask(...)` — boolean mask selecting the well-sampled grid region (by `n_eff`)

## Usage

```python
from dynamat.analysis import aggregate_by_interp, gating_mask

# runs: list of (x_array, y_array) replicate curves for one material
result = aggregate_by_interp(runs, n_grid=200, trim=0.1)
mask = gating_mask(result, min_runs=3)

x = result.grid[mask]
y = result.median[mask]
band = (result.lower[mask], result.upper[mask])
```

## Dependencies

- **Upstream**: `numpy`, `scipy` only — nothing from the rest of the platform.
- **Downstream** (what imports this package):
  - `dynamat.gui.widgets.visualization.visualization_widget` — the Visualize tab's aggregate overlay
  - `dynamat.gui.widgets.analysis.strength_model_calibration.pages._aggregate_overlay` — calibration residual overlay
  - analysis notebooks (call the reducer directly)

## Notes / Gotchas

- **Pure numpy/scipy by design.** No Qt, no ontology, no I/O — the reduction is a math kernel. Resist adding platform imports here; that is what would force the GUI dependency the package exists to avoid.
- **Smoothing tapers the selection-bias step.** Coverage thins where the population's strain limit is reached; both curves are gaussian-smoothed so that thinning tapers instead of jumping. Use `gating_mask` to drop the under-sampled tail entirely when a hard cutoff is wanted.
- **No row cap.**  `interp_runs_onto_grid` / `aggregate_by_interp` use every row of a run; the first-N `max_points` cap was removed 2026-12-10.  A caller cuts an unloading tail before (the SHPB response end, `dyn:hasResponseEndIndex`, where the processed file is read).
- **`n_eff` is per grid point.** It counts surviving runs after the per-point trim, not the input run count — it is the honest measure of how well-sampled each abscissa value is.

## See Also

- `src/dynamat/gui/widgets/plotting/aggregate_band.py` — renders an `AggregateResult` as a shaded band
- `src/dynamat/gui/widgets/visualization/README.md` — the Visualize tab that drives the reducer
