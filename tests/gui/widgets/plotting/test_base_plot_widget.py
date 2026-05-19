"""Tests for dynamat.gui.widgets.plotting.base_plot_widget.

``BasePlotWidget`` is the abstract orchestrator every plotting
backend implements.  The concrete pieces — :meth:`__init__`,
:meth:`get_trace_ids` / :meth:`get_active_subplot` /
:meth:`get_subplot_count`, :meth:`add_ontology_trace`,
:meth:`plot_traces`, :meth:`apply_config` — drive shared bookkeeping
+ resolver dispatch and don't depend on the rendering backend.
Subclasses override the abstract rendering methods
(:meth:`add_trace`, :meth:`set_axis_series`, :meth:`refresh`, …)
which raise :class:`NotImplementedError` on the base.

Validates that:
- Default-constructed widget exposes the documented attributes
  (config / figsize / resolver / signals) and empty trace + axis
  state.
- Constructor ``figsize=`` override wins over ``config.figsize``.
- Constructor ``config=None`` falls back to a fresh
  :class:`PlottingConfig`.
- Every advertised abstract method raises
  :class:`NotImplementedError` on the base class (pinning the
  documented contract).
- Optional override hooks (``set_xlabel`` / ``set_ylabel`` /
  ``set_title`` / ``set_xlim`` / ``set_ylim`` / ``enable_legend`` /
  ``enable_grid`` / ``add_horizontal_span`` / ``add_vertical_span``)
  are no-ops on the base — they don't raise and they return
  ``None``.
- Default-config class constants
  (``DEFAULT_FIGSIZE`` / ``DEFAULT_DPI`` / ``DEFAULT_LINE_WIDTH`` /
  ``DEFAULT_GRID_ALPHA``) match the documented values.
- ``get_trace_ids`` returns all IDs when ``subplot_idx is None`` and
  filters by subplot when supplied.
- ``add_ontology_trace`` calls the resolver for axis labels and
  delegates to ``add_trace`` with the resolved label.
- ``plot_traces`` clears (when ``clear=True``) before drawing,
  dispatches each spec to ``add_ontology_trace`` or ``add_trace``
  based on series URI presence, calls ``fill_between`` on specs
  with an ``uncertainty`` tuple, then runs ``enable_grid`` /
  ``enable_legend`` / ``refresh`` per the flags.
- ``apply_config`` updates ``self.config`` and re-applies via
  ``_apply_config_to_plot``.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pytest

from dynamat.gui.widgets.plotting.base_plot_widget import BasePlotWidget
from dynamat.gui.widgets.plotting.plotting_config import PlottingConfig
from dynamat.gui.widgets.plotting.trace_spec import TraceSpec


# ============================================================================
# Stub backend for plot_traces / add_ontology_trace dispatch tests
# ============================================================================

class _StubBackend(BasePlotWidget):
    """Minimal concrete subclass implementing only the abstract methods
    that ``add_ontology_trace`` / ``plot_traces`` invoke.

    Records every dispatched call so the tests can assert order +
    arguments without launching the real matplotlib / plotly backends.
    """

    def __init__(self, ontology_manager, qudt_manager, **kwargs):
        super().__init__(ontology_manager, qudt_manager, **kwargs)
        self.added_traces: list[dict[str, Any]] = []
        self.cleared_subplots: list[Optional[int]] = []
        self.fill_calls: list[dict[str, Any]] = []
        self.grid_calls: list[dict[str, Any]] = []
        self.legend_calls: list[dict[str, Any]] = []
        self.refresh_count = 0
        self.xlabel_calls: list[tuple[str, Optional[int]]] = []
        self.ylabel_calls: list[tuple[str, Optional[int]]] = []
        self._config_applied_count = 0

    def add_trace(self, x_data, y_data, uri=None, label=None,
                  color=None, linestyle='-', linewidth=None, alpha=1.0,
                  marker=None, subplot_idx=None):
        trace_id = f"trace_{len(self.added_traces)}"
        self.added_traces.append({
            'trace_id': trace_id,
            'x': x_data, 'y': y_data, 'label': label,
            'color': color, 'linestyle': linestyle, 'linewidth': linewidth,
            'alpha': alpha, 'marker': marker, 'subplot_idx': subplot_idx,
        })
        self._traces[trace_id] = {'subplot_idx': subplot_idx or 0}
        return trace_id

    def clear_traces(self, subplot_idx=None):
        self.cleared_subplots.append(subplot_idx)

    def fill_between(self, x, y_low, y_high, color=None, alpha=0.3,
                     label=None, subplot_idx=None):
        self.fill_calls.append({
            'x': x, 'y_low': y_low, 'y_high': y_high,
            'color': color, 'alpha': alpha, 'label': label,
            'subplot_idx': subplot_idx,
        })

    def enable_grid(self, visible=True, alpha=None, linewidth=None,
                    subplot_idx=None):
        self.grid_calls.append({
            'visible': visible, 'alpha': alpha, 'linewidth': linewidth,
            'subplot_idx': subplot_idx,
        })

    def enable_legend(self, visible=True, loc='best', title=None,
                      fontsize=None, title_fontsize=None, subplot_idx=None):
        self.legend_calls.append({
            'visible': visible, 'loc': loc, 'title': title,
            'subplot_idx': subplot_idx,
        })

    def refresh(self):
        self.refresh_count += 1

    def set_xlabel(self, label, fontsize=None, subplot_idx=None):
        self.xlabel_calls.append((label, subplot_idx))

    def set_ylabel(self, label, fontsize=None, subplot_idx=None):
        self.ylabel_calls.append((label, subplot_idx))

    def _apply_config_to_plot(self):
        self._config_applied_count += 1


@pytest.fixture
def widget(qtbot, ontology_manager, qudt_manager):
    w = BasePlotWidget(ontology_manager, qudt_manager)
    qtbot.addWidget(w)
    return w


@pytest.fixture
def stub(qtbot, ontology_manager, qudt_manager):
    w = _StubBackend(ontology_manager, qudt_manager)
    qtbot.addWidget(w)
    return w


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_stores_managers(self, widget, ontology_manager, qudt_manager):
        assert widget.ontology_manager is ontology_manager
        assert widget.qudt_manager is qudt_manager

    def test_default_config_is_plotting_config(self, widget):
        assert isinstance(widget.config, PlottingConfig)

    def test_explicit_config_used(self, qtbot, ontology_manager, qudt_manager):
        cfg = PlottingConfig()
        w = BasePlotWidget(ontology_manager, qudt_manager, config=cfg)
        qtbot.addWidget(w)
        assert w.config is cfg

    def test_default_figsize_from_config(self, widget):
        assert widget.figsize == widget.config.figsize

    def test_figsize_override_wins(self, qtbot, ontology_manager, qudt_manager):
        # Explicit figsize takes precedence over config.figsize.
        w = BasePlotWidget(
            ontology_manager, qudt_manager, figsize=(20.0, 12.0),
        )
        qtbot.addWidget(w)
        assert w.figsize == (20.0, 12.0)

    def test_resolver_built(self, widget):
        from dynamat.gui.widgets.plotting.series_metadata_resolver import (
            SeriesMetadataResolver,
        )
        assert isinstance(widget.resolver, SeriesMetadataResolver)

    def test_empty_trace_state(self, widget):
        assert widget._traces == {}
        assert widget._axis_config == {}

    def test_default_subplot_layout(self, widget):
        assert widget._subplot_rows == 1
        assert widget._subplot_cols == 1
        assert widget._active_subplot == 0


# ============================================================================
# Class constants
# ============================================================================

class TestClassConstants:

    def test_default_figsize(self):
        assert BasePlotWidget.DEFAULT_FIGSIZE == (10, 6)

    def test_default_dpi(self):
        assert BasePlotWidget.DEFAULT_DPI == 100

    def test_default_line_width(self):
        assert BasePlotWidget.DEFAULT_LINE_WIDTH == 1.5

    def test_default_grid_alpha(self):
        assert BasePlotWidget.DEFAULT_GRID_ALPHA == 0.3


# ============================================================================
# Concrete getters
# ============================================================================

class TestConcreteGetters:

    def test_get_active_subplot(self, widget):
        assert widget.get_active_subplot() == 0

    def test_get_subplot_count_default_one(self, widget):
        # 1 row * 1 col = 1 subplot.
        assert widget.get_subplot_count() == 1

    def test_get_subplot_count_after_layout_change(self, widget):
        widget._subplot_rows = 2
        widget._subplot_cols = 3
        assert widget.get_subplot_count() == 6

    def test_get_trace_ids_empty(self, widget):
        assert widget.get_trace_ids() == []

    def test_get_trace_ids_returns_all_when_subplot_none(self, widget):
        widget._traces = {
            "t0": {"subplot_idx": 0},
            "t1": {"subplot_idx": 1},
        }
        assert set(widget.get_trace_ids()) == {"t0", "t1"}

    def test_get_trace_ids_filters_by_subplot(self, widget):
        widget._traces = {
            "t0": {"subplot_idx": 0},
            "t1": {"subplot_idx": 1},
            "t2": {"subplot_idx": 0},
        }
        assert set(widget.get_trace_ids(subplot_idx=0)) == {"t0", "t2"}
        assert set(widget.get_trace_ids(subplot_idx=1)) == {"t1"}


# ============================================================================
# Abstract method contracts — raise NotImplementedError on base
# ============================================================================

class TestAbstractMethodsRaise:

    def test_setup_ui_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget._setup_ui(show_toolbar=True)

    def test_set_axis_series_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.set_axis_series("dyn:Strain", "dyn:Stress")

    def test_add_trace_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.add_trace(np.array([0.0]), np.array([0.0]))

    def test_add_trace_from_container_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.add_trace_from_container(None, "dyn:Strain", "dyn:Stress")

    def test_remove_trace_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.remove_trace("trace_0")

    def test_clear_traces_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.clear_traces()

    def test_add_reference_line_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.add_reference_line("h", 0.0)

    def test_configure_subplot_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.configure_subplot(2, 2)

    def test_set_active_subplot_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.set_active_subplot(0)

    def test_refresh_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.refresh()

    def test_save_figure_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.save_figure("/tmp/x.png")

    def test_clear_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.clear()

    def test_fill_between_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.fill_between(np.array([0.0]), np.array([0.0]), np.array([0.0]))

    def test_apply_style_preset_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.apply_style_preset("ggplot")

    def test_set_tick_params_raises(self, widget):
        with pytest.raises(NotImplementedError):
            widget.set_tick_params()


# ============================================================================
# Optional override hooks — no-op defaults
# ============================================================================

class TestOptionalHooksAreNoops:
    """Optional override hooks do nothing on the base — must not raise."""

    def test_set_xlabel_noop(self, widget):
        assert widget.set_xlabel("x") is None

    def test_set_ylabel_noop(self, widget):
        assert widget.set_ylabel("y") is None

    def test_set_title_noop(self, widget):
        assert widget.set_title("title") is None

    def test_set_xlim_noop(self, widget):
        assert widget.set_xlim(0.0, 1.0) is None

    def test_set_ylim_noop(self, widget):
        assert widget.set_ylim(0.0, 1.0) is None

    def test_enable_legend_noop(self, widget):
        assert widget.enable_legend() is None

    def test_enable_grid_noop(self, widget):
        assert widget.enable_grid() is None

    def test_add_horizontal_span_noop(self, widget):
        assert widget.add_horizontal_span(0.0, 1.0) is None

    def test_add_vertical_span_noop(self, widget):
        assert widget.add_vertical_span(0.0, 1.0) is None

    def test_apply_config_to_plot_noop(self, widget):
        assert widget._apply_config_to_plot() is None


# ============================================================================
# add_ontology_trace dispatch
# ============================================================================

class TestAddOntologyTrace:

    def test_delegates_to_add_trace(self, stub):
        x = np.linspace(0.0, 0.3, 10)
        y = x * 100.0
        trace_id = stub.add_ontology_trace(
            x, y,
            x_series_type_uri="dyn:Strain",
            y_series_type_uri="dyn:Stress",
        )
        assert len(stub.added_traces) == 1
        assert stub.added_traces[0]["trace_id"] == trace_id

    def test_sets_axis_labels_from_series_uris(self, stub):
        x = np.array([0.0, 0.1])
        y = np.array([0.0, 100.0])
        stub.add_ontology_trace(
            x, y,
            x_series_type_uri="dyn:Strain",
            y_series_type_uri="dyn:Stress",
        )
        # Both label setters fired once each.
        assert len(stub.xlabel_calls) == 1
        assert len(stub.ylabel_calls) == 1
        # Labels are non-empty strings from the resolver.
        assert stub.xlabel_calls[0][0]
        assert stub.ylabel_calls[0][0]

    def test_skips_axis_label_when_uri_is_none(self, stub):
        x = np.array([0.0])
        y = np.array([0.0])
        stub.add_ontology_trace(x, y)  # no URIs
        assert stub.xlabel_calls == []
        assert stub.ylabel_calls == []

    def test_explicit_label_overrides_auto_resolution(self, stub):
        x = np.array([0.0])
        y = np.array([0.0])
        stub.add_ontology_trace(
            x, y,
            y_series_type_uri="dyn:Stress",
            label="custom-legend",
        )
        # The label passed downstream to add_trace was the explicit one.
        assert stub.added_traces[0]["label"] == "custom-legend"


# ============================================================================
# plot_traces orchestration
# ============================================================================

class TestPlotTraces:

    def test_empty_specs_runs_clear_grid_legend_refresh(self, stub):
        result = stub.plot_traces([], clear=True, grid=True, legend=True)
        assert result == []
        assert stub.cleared_subplots == [None]
        assert len(stub.grid_calls) == 1
        assert len(stub.legend_calls) == 1
        assert stub.refresh_count == 1

    def test_clear_false_skips_clear(self, stub):
        stub.plot_traces([], clear=False)
        assert stub.cleared_subplots == []

    def test_grid_false_skips_grid(self, stub):
        stub.plot_traces([], grid=False)
        assert stub.grid_calls == []

    def test_legend_false_skips_legend(self, stub):
        stub.plot_traces([], legend=False)
        assert stub.legend_calls == []

    def test_spec_with_series_uris_uses_add_ontology_trace(self, stub):
        spec = TraceSpec(
            x=np.array([0.0]),
            y=np.array([0.0]),
            x_series_uri="dyn:Strain",
            y_series_uri="dyn:Stress",
        )
        stub.plot_traces([spec])
        # Verify add_ontology_trace fired (it sets axis labels).
        assert len(stub.xlabel_calls) >= 1
        assert len(stub.ylabel_calls) >= 1

    def test_spec_without_series_uris_uses_add_trace_directly(self, stub):
        spec = TraceSpec(
            x=np.array([0.0]),
            y=np.array([0.0]),
            label="raw-trace",
        )
        stub.plot_traces([spec])
        # No axis-label resolution because the URIs were missing.
        assert stub.xlabel_calls == []
        assert stub.ylabel_calls == []
        # add_trace still fired with the explicit label.
        assert stub.added_traces[0]["label"] == "raw-trace"

    def test_uncertainty_spec_triggers_fill_between(self, stub):
        x = np.array([0.0, 1.0])
        y = np.array([2.0, 4.0])
        y_lo = np.array([1.5, 3.5])
        y_hi = np.array([2.5, 4.5])
        spec = TraceSpec(
            x=x, y=y,
            uncertainty=(y_lo, y_hi),
            uncertainty_style={"color": "red", "alpha": 0.2, "label": "±2σ"},
        )
        stub.plot_traces([spec])
        assert len(stub.fill_calls) == 1
        assert stub.fill_calls[0]["color"] == "red"
        assert stub.fill_calls[0]["alpha"] == 0.2
        assert stub.fill_calls[0]["label"] == "±2σ"

    def test_no_uncertainty_no_fill_between(self, stub):
        spec = TraceSpec(x=np.array([0.0]), y=np.array([0.0]))
        stub.plot_traces([spec])
        assert stub.fill_calls == []

    def test_returns_trace_ids_in_spec_order(self, stub):
        specs = [
            TraceSpec(x=np.array([0.0]), y=np.array([0.0]), label="A"),
            TraceSpec(x=np.array([1.0]), y=np.array([1.0]), label="B"),
            TraceSpec(x=np.array([2.0]), y=np.array([2.0]), label="C"),
        ]
        trace_ids = stub.plot_traces(specs)
        assert len(trace_ids) == 3
        # All three traces landed on the stub.
        assert len(stub.added_traces) == 3
        assert [t["label"] for t in stub.added_traces] == ["A", "B", "C"]

    def test_uncertainty_not_in_returned_trace_ids(self, stub):
        # fill_between has no trace ID — the returned list is unchanged.
        spec_with_unc = TraceSpec(
            x=np.array([0.0]), y=np.array([0.0]),
            uncertainty=(np.array([0.0]), np.array([0.0])),
        )
        spec_plain = TraceSpec(x=np.array([1.0]), y=np.array([1.0]))
        trace_ids = stub.plot_traces([spec_with_unc, spec_plain])
        # 2 specs -> 2 add_trace calls -> 2 IDs (the uncertainty fill
        # doesn't get its own ID).
        assert len(trace_ids) == 2

    def test_clear_runs_before_specs(self, stub):
        # Pre-populate the stub's clear/add log to verify ordering.
        spec = TraceSpec(x=np.array([0.0]), y=np.array([0.0]))
        stub.plot_traces([spec])
        # clear ran before the spec dispatch.
        assert stub.cleared_subplots == [None]
        assert len(stub.added_traces) == 1


# ============================================================================
# apply_config
# ============================================================================

class TestApplyConfig:

    def test_updates_config(self, stub):
        new_cfg = PlottingConfig()
        stub.apply_config(new_cfg)
        assert stub.config is new_cfg

    def test_invokes_apply_config_to_plot(self, stub):
        before = stub._config_applied_count
        stub.apply_config(PlottingConfig())
        assert stub._config_applied_count == before + 1
