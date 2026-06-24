"""Unit tests for dynamat.gui.widgets.plotting.residual_overlay.

Three pure functions render the JC-PINN assessor's three-trace
residual overlay (observed / NN / JC) into any
:class:`BasePlotWidget`. The plot widget is exercised via a spy class
that records every method call — the test never touches a real
matplotlib or plotly backend.

Validates that:
- ``residual_csv_path_for`` applies the documented slug rule
  (hyphens and spaces → underscores) and lands the result at
  ``<artefact_dir>/assessment/residuals/<slug>_residual.csv``;
  existence is *not* checked.
- ``plot_residual_overlay_arrays``:
  - Clears the widget first; on empty ``strain`` returns ``False``
    and leaves the cleared canvas alone.
  - Renders exactly three traces with the documented labels and
    style triplet (Observed = black solid, NN = blue solid,
    JC = red dashed).
  - Honours the ``title`` contract: ``None`` leaves the title
    untouched (``set_title`` not called), a string sets it.
  - Forwards ``xlabel`` / ``ylabel`` / ``window_color`` verbatim.
  - Calls ``enable_grid`` and ``refresh`` at the tail of a
    successful render.
  - Loading-window markers: an all-zero ``in_window`` skips them;
    a mask with at least one true sample renders two
    ``add_reference_line("v", x, color=...)`` calls at the first
    and last true strain.
  - Silently skips marker rendering when the plot widget lacks
    ``add_reference_line``.
  - Returns ``False`` and logs when ``plot_traces`` raises — the
    cleared canvas is left as-is.
- ``plot_residual_overlay``:
  - Missing CSV → clears widget and returns ``False`` without
    raising.
  - Valid CSV → parses, delegates to
    :func:`plot_residual_overlay_arrays`, and returns ``True``.
  - CSV without an ``in_window`` column → still parses; missing
    column becomes ``in_window = 0`` per row, so no markers fire.
  - Malformed CSV (non-float field) → clears widget and returns
    ``False``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest

from dynamat.gui.widgets.plotting.residual_overlay import (
    plot_residual_overlay,
    plot_residual_overlay_arrays,
    residual_csv_path_for,
)


# ============================================================================
# Spy plot widget
# ============================================================================

class _SpyPlot:
    """Records every method call the residual-overlay helpers make."""

    def __init__(self, *, has_reference_line: bool = True, raise_on_plot: bool = False):
        self.calls: List[Tuple[str, tuple, dict]] = []
        self.traces: list = []
        self.title: str | None = None
        self.xlabel: str | None = None
        self.ylabel: str | None = None
        self.grid_on: bool = False
        self.refreshed: bool = False
        self.cleared_count: int = 0
        self.reference_lines: list = []
        self._raise_on_plot = raise_on_plot

        # Optional method — only present when has_reference_line=True
        if has_reference_line:
            self.add_reference_line = self._add_reference_line

    def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))

    def clear(self):
        self._record("clear")
        self.cleared_count += 1

    def plot_traces(self, specs):
        self._record("plot_traces", specs)
        if self._raise_on_plot:
            raise RuntimeError("simulated plot_traces failure")
        self.traces = list(specs)

    def set_title(self, t):
        self._record("set_title", t)
        self.title = t

    def set_xlabel(self, t):
        self._record("set_xlabel", t)
        self.xlabel = t

    def set_ylabel(self, t):
        self._record("set_ylabel", t)
        self.ylabel = t

    def enable_grid(self):
        self._record("enable_grid")
        self.grid_on = True

    def refresh(self):
        self._record("refresh")
        self.refreshed = True

    def _add_reference_line(self, orientation, value, **kwargs):
        self._record("add_reference_line", orientation, value, **kwargs)
        self.reference_lines.append((orientation, value, kwargs))


# ============================================================================
# residual_csv_path_for
# ============================================================================

class TestResidualCsvPathFor:

    def test_hyphens_replaced_with_underscores(self, tmp_path):
        p = residual_csv_path_for(tmp_path, "DYNML-SS316-0001")
        assert p.name == "DYNML_SS316_0001_residual.csv"

    def test_spaces_replaced_with_underscores(self, tmp_path):
        p = residual_csv_path_for(tmp_path, "test 1 alpha")
        assert p.name == "test_1_alpha_residual.csv"

    def test_mixed_hyphens_and_spaces(self, tmp_path):
        p = residual_csv_path_for(tmp_path, "T-1 A-2 B")
        assert p.name == "T_1_A_2_B_residual.csv"

    def test_parent_directory_layout(self, tmp_path):
        p = residual_csv_path_for(tmp_path, "T-1")
        # <artefact_dir>/assessment/residuals/<slug>_residual.csv
        assert p.parent.name == "residuals"
        assert p.parent.parent.name == "assessment"
        assert p.parent.parent.parent == tmp_path

    def test_existence_not_checked(self, tmp_path):
        # Path returned even when no file or even directory exists
        p = residual_csv_path_for(tmp_path / "does_not_exist", "T-1")
        assert p.exists() is False
        assert isinstance(p, Path)

    def test_already_underscored_passes_through(self, tmp_path):
        p = residual_csv_path_for(tmp_path, "DYNML_SS316_0001")
        assert p.name == "DYNML_SS316_0001_residual.csv"


# ============================================================================
# plot_residual_overlay_arrays — happy path + style contract
# ============================================================================

class TestPlotResidualOverlayArrays:

    def _make_arrays(self, n: int = 50):
        strain = np.linspace(0.0, 0.2, n)
        sigma_obs = strain * 1000.0
        sigma_nn = strain * 980.0
        sigma_model = strain * 1020.0
        return strain, sigma_obs, sigma_nn, sigma_model

    def test_returns_true_on_success(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._make_arrays()
        assert plot_residual_overlay_arrays(
            plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj,
        ) is True

    def test_clears_canvas_first(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._make_arrays()
        plot_residual_overlay_arrays(plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj)
        # First method call must be clear()
        assert plot.calls[0][0] == "clear"

    def test_renders_three_traces_in_order(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._make_arrays()
        plot_residual_overlay_arrays(plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj)
        labels = [t.label for t in plot.traces]
        # Analytic trace label defaults to "Model" (model-agnostic); callers
        # pass the model's display name.
        assert labels == ["Observed", "NN", "Model"]

    def test_observed_trace_is_black_solid(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._make_arrays()
        plot_residual_overlay_arrays(plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj)
        spec = plot.traces[0]
        assert spec.style["color"] == "#000000"
        assert spec.style["linestyle"] == "-"

    def test_nn_trace_is_blue_solid(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._make_arrays()
        plot_residual_overlay_arrays(plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj)
        spec = plot.traces[1]
        assert spec.style["color"] == "#1f77b4"
        assert spec.style["linestyle"] == "-"

    def test_jc_trace_is_red_dashed(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._make_arrays()
        plot_residual_overlay_arrays(plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj)
        spec = plot.traces[2]
        assert spec.style["color"] == "#d62728"
        assert spec.style["linestyle"] == "--"

    def test_grid_enabled_and_refresh_called(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._make_arrays()
        plot_residual_overlay_arrays(plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj)
        assert plot.grid_on is True
        assert plot.refreshed is True

    def test_default_xlabel_ylabel(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._make_arrays()
        plot_residual_overlay_arrays(plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj)
        assert plot.xlabel == "True Strain"
        assert plot.ylabel == "Stress (MPa)"

    def test_custom_xlabel_ylabel_forwarded(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._make_arrays()
        plot_residual_overlay_arrays(
            plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj,
            xlabel="ε", ylabel="σ",
        )
        assert plot.xlabel == "ε"
        assert plot.ylabel == "σ"


# ============================================================================
# Title handling
# ============================================================================

class TestTitleHandling:

    def test_title_none_does_not_call_set_title(self):
        plot = _SpyPlot()
        plot_residual_overlay_arrays(
            plot,
            strain=np.linspace(0, 1, 5),
            sigma_obs=np.zeros(5), sigma_nn=np.zeros(5), sigma_model=np.zeros(5),
            title=None,
        )
        names = [c[0] for c in plot.calls]
        assert "set_title" not in names

    def test_title_string_calls_set_title(self):
        plot = _SpyPlot()
        plot_residual_overlay_arrays(
            plot,
            strain=np.linspace(0, 1, 5),
            sigma_obs=np.zeros(5), sigma_nn=np.zeros(5), sigma_model=np.zeros(5),
            title="My title",
        )
        assert plot.title == "My title"


# ============================================================================
# Empty input early-return
# ============================================================================

class TestEmptyInput:

    def test_empty_strain_returns_false(self):
        plot = _SpyPlot()
        result = plot_residual_overlay_arrays(
            plot,
            strain=np.array([]),
            sigma_obs=np.array([]), sigma_nn=np.array([]), sigma_model=np.array([]),
        )
        assert result is False

    def test_empty_strain_clears_but_does_not_plot(self):
        plot = _SpyPlot()
        plot_residual_overlay_arrays(
            plot,
            strain=np.array([]),
            sigma_obs=np.array([]), sigma_nn=np.array([]), sigma_model=np.array([]),
        )
        assert plot.cleared_count == 1
        assert plot.traces == []
        assert plot.refreshed is False


# ============================================================================
# Loading-window markers
# ============================================================================

class TestWindowMarkers:

    def _arrays(self, n: int = 10):
        return (
            np.linspace(0.0, 1.0, n),
            np.zeros(n), np.zeros(n), np.zeros(n),
        )

    def test_all_zero_window_skips_markers(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._arrays()
        plot_residual_overlay_arrays(
            plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj,
            in_window=np.zeros_like(s, dtype=int),
        )
        assert plot.reference_lines == []

    def test_window_with_true_samples_adds_two_markers(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._arrays(n=11)
        mask = np.zeros_like(s, dtype=int)
        mask[2] = 1
        mask[7] = 1
        plot_residual_overlay_arrays(
            plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj,
            in_window=mask,
        )
        assert len(plot.reference_lines) == 2
        # First marker at first true strain
        assert plot.reference_lines[0][0] == "v"
        assert plot.reference_lines[0][1] == pytest.approx(s[2])
        # Second at last true strain
        assert plot.reference_lines[1][1] == pytest.approx(s[7])

    def test_marker_color_forwarded(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._arrays()
        mask = np.ones_like(s, dtype=int)
        plot_residual_overlay_arrays(
            plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj,
            in_window=mask, window_color="purple",
        )
        assert plot.reference_lines[0][2]["color"] == "purple"
        assert plot.reference_lines[1][2]["color"] == "purple"

    def test_widget_without_add_reference_line_skips_silently(self):
        plot = _SpyPlot(has_reference_line=False)
        s, so, sn, sj = self._arrays()
        mask = np.ones_like(s, dtype=int)
        result = plot_residual_overlay_arrays(
            plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj,
            in_window=mask,
        )
        assert result is True
        assert plot.reference_lines == []  # method was absent; silent skip

    def test_boolean_mask_works(self):
        plot = _SpyPlot()
        s, so, sn, sj = self._arrays()
        mask = np.zeros_like(s, dtype=bool)
        mask[3] = True
        plot_residual_overlay_arrays(
            plot, strain=s, sigma_obs=so, sigma_nn=sn, sigma_model=sj,
            in_window=mask,
        )
        assert len(plot.reference_lines) == 2


# ============================================================================
# plot_traces failure path
# ============================================================================

class TestPlotTracesFailure:

    def test_returns_false_when_plot_traces_raises(self):
        plot = _SpyPlot(raise_on_plot=True)
        s = np.linspace(0, 1, 5)
        result = plot_residual_overlay_arrays(
            plot, strain=s,
            sigma_obs=np.zeros(5), sigma_nn=np.zeros(5), sigma_model=np.zeros(5),
        )
        assert result is False

    def test_canvas_still_cleared_on_failure(self):
        plot = _SpyPlot(raise_on_plot=True)
        s = np.linspace(0, 1, 5)
        plot_residual_overlay_arrays(
            plot, strain=s,
            sigma_obs=np.zeros(5), sigma_nn=np.zeros(5), sigma_model=np.zeros(5),
        )
        assert plot.cleared_count == 1


# ============================================================================
# plot_residual_overlay (CSV wrapper)
# ============================================================================

class TestPlotResidualOverlayCsv:

    def _write_csv(self, path: Path, rows: list[dict], header: list[str]):
        import csv as _csv
        with open(path, "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    def test_missing_file_returns_false(self, tmp_path):
        plot = _SpyPlot()
        result = plot_residual_overlay(plot, tmp_path / "does_not_exist.csv")
        assert result is False
        assert plot.cleared_count == 1

    def test_valid_csv_renders_overlay(self, tmp_path):
        csv_path = tmp_path / "residual.csv"
        self._write_csv(
            csv_path,
            rows=[
                {"strain": "0.0", "sigma_obs": "0.0", "sigma_nn": "0.0", "sigma_jc": "0.0", "in_window": "0"},
                {"strain": "0.1", "sigma_obs": "100.0", "sigma_nn": "98.0", "sigma_jc": "102.0", "in_window": "1"},
                {"strain": "0.2", "sigma_obs": "200.0", "sigma_nn": "196.0", "sigma_jc": "204.0", "in_window": "1"},
            ],
            header=["strain", "sigma_obs", "sigma_nn", "sigma_jc", "in_window"],
        )
        plot = _SpyPlot()
        assert plot_residual_overlay(plot, csv_path) is True
        assert len(plot.traces) == 3
        assert plot.refreshed is True

    def test_csv_window_flags_drive_markers(self, tmp_path):
        csv_path = tmp_path / "residual.csv"
        self._write_csv(
            csv_path,
            rows=[
                {"strain": "0.0", "sigma_obs": "0", "sigma_nn": "0", "sigma_jc": "0", "in_window": "0"},
                {"strain": "0.1", "sigma_obs": "1", "sigma_nn": "1", "sigma_jc": "1", "in_window": "1"},
                {"strain": "0.2", "sigma_obs": "2", "sigma_nn": "2", "sigma_jc": "2", "in_window": "0"},
            ],
            header=["strain", "sigma_obs", "sigma_nn", "sigma_jc", "in_window"],
        )
        plot = _SpyPlot()
        plot_residual_overlay(plot, csv_path)
        assert len(plot.reference_lines) == 2

    def test_csv_without_in_window_column_defaults_to_zero(self, tmp_path):
        csv_path = tmp_path / "residual.csv"
        self._write_csv(
            csv_path,
            rows=[
                {"strain": "0.0", "sigma_obs": "0", "sigma_nn": "0", "sigma_jc": "0"},
                {"strain": "0.1", "sigma_obs": "1", "sigma_nn": "1", "sigma_jc": "1"},
            ],
            header=["strain", "sigma_obs", "sigma_nn", "sigma_jc"],
        )
        plot = _SpyPlot()
        assert plot_residual_overlay(plot, csv_path) is True
        # All rows default to 0 → no markers
        assert plot.reference_lines == []

    def test_malformed_csv_returns_false(self, tmp_path):
        csv_path = tmp_path / "residual.csv"
        # Non-float in sigma_obs
        self._write_csv(
            csv_path,
            rows=[
                {"strain": "0.0", "sigma_obs": "not_a_number", "sigma_nn": "0", "sigma_jc": "0", "in_window": "0"},
            ],
            header=["strain", "sigma_obs", "sigma_nn", "sigma_jc", "in_window"],
        )
        plot = _SpyPlot()
        result = plot_residual_overlay(plot, csv_path)
        assert result is False
        # Widget cleared at least once during the failure path
        assert plot.cleared_count >= 1

    def test_title_and_axis_labels_forwarded_through(self, tmp_path):
        csv_path = tmp_path / "residual.csv"
        self._write_csv(
            csv_path,
            rows=[
                {"strain": "0.0", "sigma_obs": "0", "sigma_nn": "0", "sigma_jc": "0", "in_window": "0"},
            ],
            header=["strain", "sigma_obs", "sigma_nn", "sigma_jc", "in_window"],
        )
        plot = _SpyPlot()
        plot_residual_overlay(plot, csv_path, title="MyTest", xlabel="X", ylabel="Y", window_color="orange")
        assert plot.title == "MyTest"
        assert plot.xlabel == "X"
        assert plot.ylabel == "Y"
