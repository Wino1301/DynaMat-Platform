# Plotting

Backend-agnostic plotting widgets — Matplotlib + Plotly behind a shared abstract base.

## Role in the Platform

The platform's reusable plotting surface for every wizard, dialog, and notebook that needs to render `dyn:DataSeries` arrays. An abstract `BasePlotWidget` orchestrates series management, axis-label resolution, subplot composition, and config application; concrete adapters `MatplotlibPlotWidget` and `PlotlyPlotWidget` translate the shared API into the two backends. Backend selection is driven by `Config.PLOT_BACKEND` with explicit override at the call site via `create_plot_widget`. Promoted out of `widgets/base/plotting/` to a top-level subpackage in Phase 3 of the widgets refactor — the docstring + README pass and the package move landed in the same commit.

## Ontology Terms Used

Classes:
- `dyn:`SeriesType`` (e.g. `dyn:Stress`, `dyn:Strain`, `dyn:Time`) — drives axis labels and legend strings via `SeriesMetadataResolver`

Properties:
- `dyn:hasQuantityKind` / `dyn:hasSeriesUnit` — resolve series-type → axis-unit
- `qudt:hasQuantityKind` / `qudt:unit` — QUDT cross-reference for unit symbols
- `rdfs:label` — display name for the series type

## Public API

Orchestration:
- `BasePlotWidget` — abstract base; subclass and override the rendering-side methods
- `create_plot_widget(...)` — factory honouring `Config.PLOT_BACKEND` with fallback
- `get_available_backends()` / `is_backend_available(backend)` — capability probes

Backends:
- `MatplotlibPlotWidget` — always available; embeds `FigureCanvasQTAgg`
- `PlotlyPlotWidget` — optional (requires `plotly` + `PyQtWebEngine`); embeds `QWebEngineView`
- `DataSeriesPlotWidget` — backwards-compat alias for `MatplotlibPlotWidget`

Data export (matplotlib backend):
- `MatplotlibPlotWidget.export_data(path, visible_only=True)` — what the figure shows, as a CSV table; returns the kinds of artists it had to leave out (normally none)
- `MatplotlibPlotWidget.open_export_dialog()` — the toolbar's "CSV" button: asks for a file (the file type picks visible range or all points) and warns first when a plotted material is export controlled
- `BasePlotWidget.controlled_materials` — callable naming those materials; whoever creates the plot sets it (`BaseWizardPage._create_plot` does, from `_plotted_materials()`)

Side primitives:
- `PlottingConfig` — style dataclass (figure / line / font / legend / grid)
- `TraceSpec` — declarative per-trace dataclass consumed by `BasePlotWidget.plot_traces` for batch panel rendering
- `PlotSettingsDialog` — runtime editor for `PlottingConfig`
- `SeriesMetadataResolver` — `dyn:`SeriesType`` URI → axis label / legend / unit symbol
- `DataSeriesWidget` — URI-keyed numpy storage container (no UI)
- `ColormapLegend` — horizontal matplotlib-colormap strip widget with min/max value labels; companion to plots whose traces are rate-coded by a scalar quantity (backend-agnostic — the underlying plot widgets have no portable colorbar API across matplotlib/plotly)
- `ColorByCombo` / `ColorByLegend` / `field_colors(field)` — let the user choose the value the curves are colored by: the selector, the key under the plot (a strip for a number, named swatches for a category, gray for "not recorded"), and one color per curve. `value_colors(values)` colors plain numbers the same way. The choices are `ComparisonField` objects from `ontology.query.comparison_fields`

Residual-overlay helpers (added 2026-05-16 for the calibration wizard's residual / checkpoint / forward-validation pages):
- `plot_residual_overlay_arrays(plot, *, strain, sigma_obs, sigma_nn, sigma_model, in_window=None, title=None, analytic_label="Model", …) -> bool` — core renderer; clears the canvas, draws σ_obs (black solid) / σ_NN (blue solid) / the analytic constitutive surface (red dashed, legend `analytic_label`), brackets the loading window with two vertical reference lines. `sigma_model` is model-agnostic (Johnson-Cook or Zerilli-Armstrong); callers pass the model's display name as `analytic_label`.
- `plot_residual_overlay(plot, csv_path, *, title=None, …) -> bool` — CSV variant; parses an assessor per-test residual CSV and delegates to the array form.
- `residual_csv_path_for(artefact_dir, test_id) -> Path` — centralises the slug rule `test_id.replace("-", "_").replace(" ", "_")` that matches `ModelAssessor._write_residual_csv`.

Re-exported through `dynamat.gui.widgets.plotting` directly (the parent `widgets/__init__.py` exposes the `plotting` submodule). The legacy `widgets.base` no longer re-exports plotting symbols — that surface is the post-Phase-3 clean-slate location.

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.ontology.qudt import QUDTManager
from dynamat.gui.widgets.plotting import (
    create_plot_widget, PlottingConfig, DataSeriesWidget,
)

om = OntologyManager()
qudt = om.qudt_manager  # or QUDTManager(); qudt.load()

# Backend chosen by Config.PLOT_BACKEND (or override with backend=...)
plot = create_plot_widget(om, qudt, figsize=(10, 6))

# Ontology-driven axis labels — "Strain" + "Stress (MPa)"
plot.set_axis_series("dyn:Strain", "dyn:Stress")

# Add a single trace
plot.add_trace(strain, stress, label="1-wave", color="blue")

# Or feed from a DataSeriesWidget container
container = DataSeriesWidget()
container.capture_from_results(results, series_metadata)
plot.add_trace_from_container(container, "dyn:Strain", "dyn:Stress")

# Reference lines
plot.add_reference_line("h", 300, color="red", linestyle="--", label="Yield")

plot.enable_grid()
plot.enable_legend()
plot.refresh()

# Export the picture, or the data in view
plot.save_figure("stress_strain.png", dpi=300)
plot.export_data("stress_strain.csv")

# Multi-panel layout
plot.configure_subplot(1, 3)
plot.set_active_subplot(0)
plot.set_axis_series("dyn:Time", "dyn:Voltage")
plot.add_trace(time, incident, label="Incident", color="blue")
plot.add_trace(time, transmitted, label="Transmitted", color="red")
plot.set_active_subplot(1)
plot.set_axis_series("dyn:Strain", "dyn:Stress")
plot.add_trace(strain, stress, label="1-wave")
plot.refresh()
```

Declarative panel rendering via `TraceSpec` + `plot_traces`:

```python
from dynamat.gui.widgets.plotting import TraceSpec

specs = [
    TraceSpec(
        x=strain_1w, y=stress_1w,
        x_series_uri='dyn:Strain', y_series_uri='dyn:Stress',
        analysis_method='1-wave',
        style={'color': 'blue', 'linewidth': 2.0},
        uncertainty=(stress_1w * (1 - rel_unc),
                     stress_1w * (1 + rel_unc)),
        uncertainty_style={'color': 'blue', 'alpha': 0.12,
                           'label': f'±{rel_unc:.2%}'},
    ),
    TraceSpec(
        x=strain_3w, y=stress_3w, label='3-wave',
        style={'color': 'blue', 'linestyle': '--',
               'linewidth': 2.0, 'alpha': 0.7},
    ),
]
plot.plot_traces(specs)        # clear=True, grid=True, legend=True by default
plot.plot_traces(more_specs, clear=False)   # overlay onto existing panel
```

`plot_traces` dispatches each `TraceSpec` to `add_ontology_trace` (when its
series URIs are populated) or `add_trace` (otherwise), then draws optional
uncertainty bands via `fill_between`. The imperative primitives stay
public for interactive cases — adding a reference line, mutating a trace
after render, etc.

Per-trace unit override (data converted at runtime to a non-default unit)
is honoured by `TraceSpec.x_unit_uri` / `y_unit_uri`, `add_ontology_trace`,
and `add_trace_from_container`:

```python
TraceSpec(
    x=time, y=stress_GPa,
    x_series_uri='dyn:Time', y_series_uri='dyn:Stress',
    y_unit_uri='unit:GigaPA',     # stress data converted from MPa
    label='1-wave (GPa)',
)
```

Custom styling via `PlottingConfig`:

```python
cfg = PlottingConfig(
    figsize=(8, 6), dpi=300,
    title_font_size=18.0, axis_label_font_size=16.0,
    line_width=2.0, grid_alpha=0.2,
)
plot = create_plot_widget(om, qudt, config=cfg)

# Update at runtime
plot.apply_config(cfg.replace(line_width=2.5))

# Or open the runtime editor dialog
plot.open_settings_dialog()
```

Companion colormap legend (stack under a rate-coded plot when the
backend's native colorbar is unavailable or you want a Qt-native
strip):

```python
from dynamat.gui.widgets.plotting import ColormapLegend

legend = ColormapLegend(
    cmap_name="plasma",
    quantity_label="Strain rate (/s)",
    value_format="{:.0f}",
    caption="Gray = excluded · Color = used",    # optional leading text
)
container_layout.addWidget(plot)
container_layout.addWidget(legend)
legend.set_range(50.0, 8000.0)   # called once data lands
```

Curves colored by a value the user chooses (the calibration Dataset page
and the Visualize tab):

```python
from dynamat.gui.widgets.plotting import ColorByCombo, ColorByLegend, field_colors
from dynamat.gui.widgets.plotting.color_by import CATEGORY_COLORS
from dynamat.ontology.query import differing_fields, record_values

combo = ColorByCombo(plain="One color per curve")   # without `plain` there is always a value
legend = ColorByLegend()                            # hidden until show_field gets a field
records = [record_values(om, graph, test_uri, specimen_uri) for ...]
combo.set_fields(differing_fields(om, records, max_categories=len(CATEGORY_COLORS)))
combo.fieldChanged.connect(redraw)                  # only when the user changes it

# in redraw():
field = combo.field()                               # None: plain colors
legend.show_field(field)
for i, color in enumerate(field_colors(field)):     # one per record, in order
    plot.add_trace(x[i], y[i], color=color, label=field.tag(name[i], i))   # "SS316-0040, 21.7 m/s"
```

The name with the value is what a CSV export writes over the curve's
columns, so a reader of the table can color the curves again.

Residual-overlay primitive (consumed by the calibration wizard's Page 6
*Residual Overlay*, Page 7 *Checkpoint Progression* tabs, and any future
consumer that needs the same three-trace overlay):

```python
from dynamat.gui.widgets.plotting import (
    plot_residual_overlay, plot_residual_overlay_arrays,
    residual_csv_path_for,
)

# CSV variant — consumer just needs the assessor's per-test path.
csv_path = residual_csv_path_for(artefact_dir, test_id)
plot_residual_overlay(plot, csv_path, title=f"{test_id} · CCC={ccc:.3f}")

# Array variant — for callers that already hold the arrays (e.g. running
# the network at plot time from a checkpoint).
plot_residual_overlay_arrays(
    plot,
    strain=test.strain, sigma_obs=test.stress,
    sigma_nn=sigma_nn_pred, sigma_model=sigma_model_pred,
    in_window=test.w_point, title=f"{stage} — {test.test_id}",
    analytic_label=state.model.display_name,
)
```

Both forms return `True` on a clean render, `False` on missing/empty input
(callers handle their own user-facing fallback).

Backend probing:

```python
from dynamat.gui.widgets.plotting import (
    get_available_backends, is_backend_available,
)
print(get_available_backends())          # ['matplotlib'] or ['matplotlib', 'plotly']
print(is_backend_available("plotly"))    # False if PyQtWebEngine missing
```

### The exported table

Each series has its own columns, `<series> | <axis label>`, because traces need not share their x values; shorter columns end in blank cells.

| On the plot | Columns |
|---|---|
| trace, reference line | x, y |
| uncertainty band, shaded span | x, y low, y high |
| bars, histogram | name (or from / to), value, error-bar low / high |
| heatmap | x, y, value; one row per cell |
| other filled area | x, y of its outline |

A band without a legend entry is called `<its trace> band`. Series of a figure with several panels start with `panel N: `. A blank row inside a trace is a break in its line. To draw it again:

```python
import pandas as pd, matplotlib.pyplot as plt

table = pd.read_csv("stress_strain.csv")
plt.plot(table["1-wave | Strain"], table["1-wave | Stress (MPa)"])
```

## Dependencies

- **Upstream**:
  - `PyQt6` — Qt 6 widgets + `QtWebEngineWidgets` (for plotly only)
  - `matplotlib` — required for the matplotlib backend (always)
  - `plotly` + `PyQtWebEngine` + `kaleido` — required for the plotly backend (optional)
  - `numpy` — array support; `pandas` — writes the data export (imported on use)
  - `dynamat.config` — `Config.PLOT_BACKEND`
  - `dynamat.ontology` — `OntologyManager`
  - `dynamat.ontology.qudt` — `QUDTManager`
  - `dynamat.ontology.query.domain_queries` — `get_series_type_metadata`
- **Downstream**:
  - `dynamat.gui.widgets.base.base_wizard_page` — `BaseWizardPage._create_plot` is the primary in-tree caller
  - `dynamat.gui.widgets.analysis.shpb.pages.*` — every page that shows a chart goes through `_create_plot`
  - `dynamat.gui.widgets.analysis.strength_model_calibration.pages.*` — same pattern
  - Notebook code paths that import `create_plot_widget` directly

## Notes / Gotchas

- **`__init__.py` is a lazy ([PEP 562](https://peps.python.org/pep-0562/)) facade, and that is load-bearing.** Every re-export materialises on first attribute access, so importing this package costs nothing by itself. It sits on the *startup* path — `specimen_form` → `widgets` → `forms` → `base` → `base_wizard_page` → here — and the eager facade pulled matplotlib, plotly, and (via `aggregate_band` → `dynamat.analysis`) pandas + pyarrow before the main window could paint, for a stack the landing screen never draws with. Measured at ~590 ms of a ~2.75 s `import specimen_form`. Pinned by `tests/gui/test_lazy_facade.py::TestPlottingFacadeIsLazy`; `dynamat/gui/__init__.py` and `dynamat/gui/parsers/__init__.py` are lazy for the same reason.
- **Do not import plotting symbols at module scope from anything on the startup path.** `from ...plotting import plot_aggregate_band` at module level defeats the facade — `from ... import` forces resolution immediately, so the submodule (and its pandas/matplotlib) loads anyway. Import inside the function that plots. Five call sites already follow this: `base_wizard_page._create_plot`, `visualization_widget` (×2), `_aggregate_overlay.render_aggregate`, `residual_overlay_page._render_single_overlay`, `model_browser_page._on_compute_predictions`.
- **`BasePlotWidget` is an orchestrator, not a backend.** Don't instantiate it directly — pyshacl will succeed but every rendering call will raise `NotImplementedError`. Use `create_plot_widget` or instantiate one of the concrete subclasses.
- **The export reads the figure, not the tracked traces.** Pages draw heatmaps, bars and lines straight on the axes, and the toolbar zooms and edits a plot afterwards; `figure_export.read_figure` walks the artists, so all of that is in the file. The visible range keeps the point beyond each edge, so a line still reaches the edge. Not in the file: colours, axis limits and scales, text. Bands are the one thing the widget remembers for it (`_bands`), since matplotlib keeps only their outline.
- **`clear_traces` (and so `plot_traces`) also removes the bands, reference lines and spans** drawn through the widget, so add reference lines *after* `plot_traces`. Artists drawn straight on the axes stay until `clear()`. Plotly does the same only when all subplots are cleared.
- **A new plot outside `BaseWizardPage._create_plot` must set `controlled_materials` itself**, or its data export never warns; `dynamat.ontology.query.export_controlled_names` turns material URIs or specimen IDs into the names.
- **Plotly is optional.** `PlotlyPlotWidget` resolves to `None` when its submodule cannot be imported; consumers should branch on `if PlotlyPlotWidget is None`. The factory transparently falls back to matplotlib when plotly is unavailable. Note this degradation applies *only* to names in `_OPTIONAL` — every other unresolvable name still raises `AttributeError`, so a typo fails loudly instead of silently binding `None`.
- **`Config.PLOT_BACKEND` is read at widget construction time.** Changing it after the widget is built has no effect on existing instances. Pass `backend=...` to override per call site.
- **Ontology-driven labels rely on `dyn:`SeriesType`` having quantity-kind + unit.** Series types missing these annotations fall back to title-cased local names (e.g. `dyn:Strain` → `"Strain"` with no unit). Add `dyn:hasQuantityKind` / `dyn:hasSeriesUnit` to fix.
- **`DataSeriesPlotWidget` is a deprecated alias.** Kept in the public API for backwards compatibility; new code should use `MatplotlibPlotWidget` directly. Removal pending a future cleanup pass.
- **Logging:** enable debug visibility with `logging.getLogger("dynamat.gui.widgets.plotting").setLevel(logging.DEBUG)`.

## See Also

- `src/dynamat/gui/widgets/base/README.md` — sibling base widgets (no longer re-exports plotting symbols)
- `src/dynamat/ontology/qudt/README.md` — QUDT manager that resolves unit symbols
- `src/dynamat/config.py` — `Config.PLOT_BACKEND` global default
- `memory/project_widgets_refactor_plan.md` — refactor plan; plotting promotion is Phase 3
