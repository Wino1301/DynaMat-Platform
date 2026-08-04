# Analysis Components

Cross-pathway reusable panel builders consumed by every analysis wizard (SHPB, strength-model calibration, future pathways).

## Role in the Platform

Each component is a pure builder — takes raw data + ontology URIs + styling and returns a `list[TraceSpec]` that the calling page passes to `BasePlotWidget.plot_traces`. No Qt, no logging, no state. Pages own the readiness checks, the plot-widget instances, and any pathway-specific recipe that composes these components into per-quantity panels.

Phase 5e.2 of the widgets refactor introduced this surface. Phase 5e.3 added `render_trust_card` for the DQV trust-card display. Phase 5f added `FitnessAssessmentPanel` for the fitness / diagnostic chip cluster shown above export-page action controls.

**`FitnessAssessmentPanel` currently has no production consumer.** The SHPB export page — its only caller — moved to the verdict-header + `render_trust_card` pair when the page gained its TTL-preview split, so the export review shows the same per-stage detail as the results page. The panel is kept for the calibration pathway it was extracted for; delete it if that reuse does not materialise.

## Public API

### Plot panels

- `SignalSpec` — per-trace dataclass (label, y, optional per-trace x, style fields, optional uncertainty band, optional per-signal `y_series_uri`)
- `multi_signal_specs(signals, *, default_x=None, x_series_uri=None, y_series_uri=None)` — universal panel builder. Covers shared-x layouts (raw signals on one time vector, training-loss curves on one epoch axis) and per-signal-x layouts (stress-strain variant comparison, observed vs predicted comparison) in one signature.

### Trust card

- `TrustCardConfig` — style overrides (tier colours, chip backgrounds, critical banner, total stages, `show_stages_line`)
- `render_trust_card(layout, *, result, stage_names, metric_tooltips, config=None)` — clears a `QVBoxLayout` and populates it from any `MetricsResult`-shaped dataclass: optional critical-failure banner, stages-completed line, fitness/diagnostic chips, per-stage metric groups with tier badges and SKOS tooltips. Pure rendering; the page owns when to call it. Set `show_stages_line=False` when the caller's own header already carries the stage count (the SHPB export page does).
- `effective_tier(metric)` — display tier of one metric; an empty `tier` resolves to `Skipped` for skipped metrics and `Failed` otherwise
- `summarize_tiers(result)` — `Counter` of tier → metric count through `effective_tier`; empty for `None`
- `load_stage_names(graph)` / `load_metric_tooltips(graph)` — the two ontology queries the card needs (`gui:hasGroupOrder` / `gui:hasFormGroup`, and `skos:prefLabel` / `rdfs:comment` on `dqv:Metric`). Both return `{}` on query failure so the card degrades to `"Stage N"` titles and untooltipped labels.

### Fitness assessment panel

- `FitnessAssessmentConfig` — style overrides (total stages, banner text, section labels, chip colours)
- `FitnessAssessmentPanel(config=None)` — owns four widgets (`stages_label`, `critical_banner`, `fitness_label`, `diagnostics_label`); `build(layout)` adds them to a layout, `update(result)` refreshes them from a `MetricsResult`-shaped object (or `None` for the empty state). Lighter-weight than `render_trust_card` — no per-stage breakdown, no SKOS tooltips, no rebuild-on-update.

```python
from dynamat.gui.widgets.analysis.shared.components import FitnessAssessmentPanel

panel = FitnessAssessmentPanel()
panel.build(my_vbox_layout)
# … later, when state.metrics_result changes …
panel.update(self.state.metrics_result)
```

## Usage

Velocity panel — three signals share the time vector:

```python
from dynamat.gui.widgets.analysis.shared.components import (
    SignalSpec, multi_signal_specs,
)

specs = multi_signal_specs(
    [
        SignalSpec('Input face', y=v_in, color='blue',
                   y_series_uri='dyn:InputFaceVelocity'),
        SignalSpec('Output face', y=v_out, color='red'),
        SignalSpec('Deformation', y=v_def, color='green', linestyle='--'),
    ],
    default_x=time,
    x_series_uri='dyn:Time',
)
plot.plot_traces(specs)
```

Stress-strain panel — variants carry their own x:

```python
specs = multi_signal_specs(
    [
        SignalSpec('1-wave', x=strain_1w, y=stress_1w,
                   color='blue', linewidth=2.0,
                   uncertainty=(stress_1w * (1 - u), stress_1w * (1 + u)),
                   uncertainty_style={'color': 'blue', 'alpha': 0.12,
                                      'label': f'±{u:.2%} systematic'}),
        SignalSpec('3-wave', x=strain_3w, y=stress_3w,
                   color='blue', linestyle='--', alpha=0.7),
        SignalSpec('True 1-wave', x=true_strain_1w, y=true_stress_1w,
                   color='red'),
        SignalSpec('True 3-wave', x=true_strain_3w, y=true_stress_3w,
                   color='red', linestyle='--', alpha=0.7),
    ],
    x_series_uri='dyn:Strain',
    y_series_uri='dyn:Stress',
)
plot.plot_traces(specs)
```

Trust card from the SHPB results page:

```python
from dynamat.gui.widgets.analysis.shared.components import render_trust_card

# self.state.metrics_result is a MetricsResult dataclass
render_trust_card(
    self._trust_card_layout,
    result=self.state.metrics_result,
    stage_names=self._stage_names,         # {0: 'Critical Diagnostics', 1: 'Signal Quality', ...}
    metric_tooltips=self._metric_tooltips,  # {'GDI': 'Geometric Distortion Index\n\n...', ...}
)
```

The SPARQL queries behind `stage_names` / `metric_tooltips` live in this module (`load_stage_names` / `load_metric_tooltips`); the SHPB results and export pages both call them, so there is one query per lookup, not one per page.

## Design Notes

- **First trace anchors axes.** The panel-level `x_series_uri` / `y_series_uri` are applied only to the first trace's `TraceSpec`. Subsequent traces leave the URIs `None`, so `BasePlotWidget.add_ontology_trace` does not re-set the axis labels for every trace.
- **Per-signal `y_series_uri` override.** A `SignalSpec` may declare its own `y_series_uri`. When set, that wins for the signal's TraceSpec — useful when traces in the same panel describe different quantities (e.g. one stress curve + one velocity curve sharing time).
- **Empty signals list is valid.** Produces `[]`; passing that to `plot_traces` (default `clear=True` / `refresh=True`) clears the panel and refreshes.
- **`default_x` is sliced to `y` length.** When a signal's y array is shorter than the shared x (typical for time-windowed segments), the panel slices `default_x[:len(y)]` automatically. Per-signal `x` is used as-is.

## Dependencies

- **Upstream**: `dynamat.gui.widgets.plotting.trace_spec.TraceSpec`, numpy
- **Downstream**: `dynamat.gui.widgets.analysis.shpb.pages.*`, `dynamat.gui.widgets.analysis.strength_model_calibration.pages.*`

## See Also

- `dynamat/gui/widgets/plotting/README.md` — `BasePlotWidget.plot_traces` and the underlying `TraceSpec` dataclass
- `memory/project_widgets_refactor_plan.md` — refactor plan; this surface is Phase 5e.2
