# Visualize (visualization)

Browse saved experiments and plot any two of their data columns.

## Role in the Platform

The top-level Visualize ribbon activity. The user picks one or more specimens
from the saved data tree, checks any combination of data kinds (**Raw**,
**Processed**, **Simulation** — independent, so processed + simulation overlay
experiment vs. sim), then selects an X column and one or more Y columns; the
plot redraws with ontology-resolved axis labels and units. One trace is drawn
per (source, checked-Y) pair, so a raw file's incident and transmitted pulses
overlay against time, and a specimen's experimental and simulated stress-strain
curves overlay on one axis (sim drawn dashed). A "Show uncertainty" toggle
shades each experiment series' relative standard uncertainty (from the saved
test TTL) as a `y +/- |y|*u` ribbon, and an "Aggregate" action reduces a
material's repeats to a median + spread band via `dynamat.analysis`. "Color by"
colors the curves by a value that differs between the selected tests (strain
rate, striker velocity, material, batch, ...) instead of one color each. "Export
Data" writes the curves in view to a CSV file (see the plotting README). The
platform's existing plotting stack does the rendering and settings dialog, so
this widget is mostly orchestration: discovery, file load, the X/Y selectors,
and a redraw callback over a `list[PlotDataSource]`.

## Ontology Terms Used

- `dyn:SeriesType`, `dyn:hasColumnName`, `dyn:hasDefaultColumnName` — resolve a DataFrame column to its series metadata (label / unit / quantity kind); simulation curves use the *base* column names (`true_stress`, not `true_stress_1w`)
- `dyn:DataSeries`, `dyn:TrueStress` — example series the plot draws
- `dyn:hasSpecimenBatchID` — groups specimens for the aggregate overlay
- `qudt:relativeStandardUncertainty` — the per-series uncertainty shaded by the "Show uncertainty" toggle

## Public API

Classes:
- `VisualizationWidget` — the activity widget (specimen picker, kind checkboxes, X/Y selectors, uncertainty + aggregate toggles)
- `PlotDataSource` — one loaded file: DataFrame + per-column ontology-resolved series metadata
- `TestFiles` — one specimen's discovered `raw/` + `processed/` files

Functions:
- `discover_tests(...)` — walk the specimen roots, group each specimen's data files into a `TestFiles`
- `load_source(...)` — read one file into a `PlotDataSource` (DataFrame + resolved column metadata)
- `data_source.test_values(test, om)` — what a test's curves can be colored by: the values of its test and specimen records and of its processed curve

## Usage

```python
from dynamat.gui.widgets.visualization import discover_tests, load_source

tests = discover_tests(config)                    # one TestFiles per specimen
source = load_source(tests[0].processed[0], om)   # DataFrame + column series metadata
df, meta = source.dataframe, source.column_metadata

# The Qt widget (the `visualize` activity):
from dynamat.gui.widgets.visualization import VisualizationWidget
```

## Dependencies

- **Upstream** (what this package imports from):
  - `dynamat.ontology` — series-metadata resolution (label / unit / quantity kind) per column
  - `dynamat.analysis` — `aggregate_by_interp`, `gating_mask` for the aggregate overlay
  - `dynamat.config` — `specimen_roots()` discovery roots
  - `dynamat.mechanical.shpb.io.series_config` — series metadata for SHPB columns
  - `dynamat.ontology.query.comparison_fields` — which values the tests can be colored by
  - `dynamat.gui.widgets.plotting` — the rendering stack + settings dialog, the "Color by" selector, colors and key
- **Downstream** (what imports this package):
  - `dynamat.gui.main_window` — wires `VisualizationWidget` into the `visualize` activity
  - `dynamat.gui.widgets.analysis.strength_model_calibration` (evaluation / jcfit-summary / aggregate-overlay pages) — reuse `aggregate_dialog.AggregateConfig`

## Notes / Gotchas

- **Independent data-kind checkboxes.** Raw / Processed / Simulation are not mutually exclusive — checking Processed + Simulation is how experiment-vs-sim overlay works (one trace per source x checked-Y; sim dashed).
- **Simulation uses base series-type names.** Sim curves key on the ontology's *base* column names (`true_stress`), not the SHPB-specific suffixed ones (`true_stress_1w`), so a sim and an experiment column line up on one axis.
- **Single-source load, list-of-sources state.** `load_source` deliberately loads one file per call; the widget keeps a `list[PlotDataSource]` so multi-file overlay is purely additive — load more, iterate the same list.
- **Processed sources stop at the response end (2026-12-10).**  `load_source(test, "processed", ...)` keeps the rows before the test's `dyn:hasResponseEndIndex` (read from the test TTL with `mechanical.shpb.io.response_end`); raw sources are never cut.  That per-test end replaced the aggregate dialog's global "Max rows / run" (`AggregateConfig.max_points`), one count for every test, which cut the unloading tail badly when the tests differ in length.
- **A color value belongs to the test, not to the file (2026-12-15).**  A specimen's raw, processed and simulated curves share one color; simulations stay dashed, and with several Y columns checked the line style tells the columns apart.  An opened file has no record, so it is gray ("not recorded") beside others and offers no values alone.  The strain rate, peak stress and maximum strain are those of the loading window with the calibration loader's default settings (`CalibrationExperimentLoader.detect_loading_window`), so they equal the calibration Dataset page's unless that run sets limits of its own.  Above 8 curves the plot's own legend is left out in this mode (it would cover them, and shared colors cannot name a curve).  The aggregate view keeps its own color per material.
- **A test's record is parsed once per load.**  `_read_record` keeps the last few parsed TTLs by path, time stamp and size: the uncertainty, the response end and the color values all read the same file.
- **`aggregate_dialog` is shared.** `AggregateConfig` / `AggregateSettingsDialog` are reused by the calibration wizard's overlay pages, not just this tab — change their shape with that consumer in mind.

## See Also

- `src/dynamat/gui/widgets/inspection/README.md` — the metadata twin (renders TTL, not data columns)
- `src/dynamat/analysis/README.md` — the aggregate reducer behind the overlay
- `src/dynamat/gui/widgets/plotting/` — the rendering stack this widget orchestrates
