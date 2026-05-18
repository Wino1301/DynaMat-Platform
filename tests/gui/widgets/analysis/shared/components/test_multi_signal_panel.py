"""Unit tests for dynamat.gui.widgets.analysis.shared.components.multi_signal_panel.

``multi_signal_specs`` is a pure builder — no Qt, no ontology, no I/O —
that turns an iterable of ``SignalSpec`` into a list of ``TraceSpec``
for :meth:`BasePlotWidget.plot_traces`.

Validates that:
- Empty input produces an empty list (the "clear panel" idiom).
- A signal without ``x`` falls back to ``default_x``; missing both
  raises ``ValueError`` naming the signal label.
- When the shared ``default_x`` is longer than ``y`` it is sliced to
  ``len(y)``; equal-length or shorter arrays pass through untouched.
- Panel-level ``x_series_uri`` and ``y_series_uri`` anchor only on the
  FIRST trace (avoids duplicate axis-label resolution downstream).
- A per-signal ``y_series_uri`` always wins for that trace's y-axis URI
  — including overriding the first-trace inheritance.
- Per-signal styling fields (``color``, ``linestyle``, ``linewidth``,
  ``alpha``) round-trip into ``TraceSpec.style``.
- ``uncertainty`` and ``uncertainty_style`` round-trip; the dict is
  defensively *copied* into each ``TraceSpec`` so callers mutating
  their style afterwards do not leak into already-built specs.
- ``SignalSpec`` defaults match the documented contract.
"""

import numpy as np
import pytest

from dynamat.gui.widgets.analysis.shared.components.multi_signal_panel import (
    SignalSpec,
    multi_signal_specs,
)
from dynamat.gui.widgets.plotting.trace_spec import TraceSpec


# ============================================================================
# SignalSpec dataclass defaults
# ============================================================================

class TestSignalSpecDefaults:

    def test_label_and_y_required(self):
        y = np.zeros(3)
        spec = SignalSpec(label="A", y=y)
        assert spec.label == "A"
        assert spec.y is y

    def test_x_defaults_to_none(self):
        spec = SignalSpec(label="A", y=np.zeros(3))
        assert spec.x is None

    def test_color_defaults_to_none(self):
        assert SignalSpec(label="A", y=np.zeros(3)).color is None

    def test_linestyle_defaults_solid(self):
        assert SignalSpec(label="A", y=np.zeros(3)).linestyle == "-"

    def test_linewidth_defaults_to_1p5(self):
        assert SignalSpec(label="A", y=np.zeros(3)).linewidth == pytest.approx(1.5)

    def test_alpha_defaults_to_1(self):
        assert SignalSpec(label="A", y=np.zeros(3)).alpha == pytest.approx(1.0)

    def test_uncertainty_defaults_to_none(self):
        assert SignalSpec(label="A", y=np.zeros(3)).uncertainty is None

    def test_uncertainty_style_defaults_to_none(self):
        assert SignalSpec(label="A", y=np.zeros(3)).uncertainty_style is None

    def test_y_series_uri_defaults_to_none(self):
        assert SignalSpec(label="A", y=np.zeros(3)).y_series_uri is None


# ============================================================================
# Empty input
# ============================================================================

class TestEmptyInput:

    def test_empty_iterable_returns_empty_list(self):
        assert multi_signal_specs([]) == []

    def test_empty_generator_returns_empty_list(self):
        assert multi_signal_specs(iter([])) == []


# ============================================================================
# x-axis resolution: per-signal vs shared default
# ============================================================================

class TestXAxisResolution:

    def test_per_signal_x_used_when_set(self):
        x_a = np.array([0.0, 1.0, 2.0])
        x_b = np.array([10.0, 11.0, 12.0])
        specs = multi_signal_specs([
            SignalSpec(label="A", y=np.array([1.0, 2.0, 3.0]), x=x_a),
            SignalSpec(label="B", y=np.array([4.0, 5.0, 6.0]), x=x_b),
        ])
        assert specs[0].x is x_a
        assert specs[1].x is x_b

    def test_default_x_used_when_signal_x_missing(self):
        t = np.array([0.0, 1.0, 2.0])
        specs = multi_signal_specs(
            [SignalSpec(label="A", y=np.array([0.0, 1.0, 2.0]))],
            default_x=t,
        )
        assert specs[0].x is t

    def test_missing_x_and_default_raises(self):
        with pytest.raises(ValueError, match="A"):
            multi_signal_specs([SignalSpec(label="A", y=np.zeros(3))])

    def test_default_x_longer_than_y_is_sliced(self):
        t = np.arange(10, dtype=float)
        y = np.array([1.0, 2.0, 3.0])
        specs = multi_signal_specs(
            [SignalSpec(label="A", y=y)],
            default_x=t,
        )
        assert specs[0].x is not t  # sliced view, not the original
        np.testing.assert_array_equal(specs[0].x, t[:3])

    def test_per_signal_x_longer_than_y_is_sliced(self):
        x = np.arange(10, dtype=float)
        y = np.array([1.0, 2.0, 3.0])
        specs = multi_signal_specs([SignalSpec(label="A", y=y, x=x)])
        assert specs[0].x is not x
        np.testing.assert_array_equal(specs[0].x, x[:3])

    def test_x_equal_length_to_y_passes_through_unchanged(self):
        x = np.arange(3, dtype=float)
        y = np.zeros(3)
        specs = multi_signal_specs([SignalSpec(label="A", y=y, x=x)])
        assert specs[0].x is x


# ============================================================================
# Panel-level URI anchoring (first-trace only)
# ============================================================================

class TestPanelUriAnchoring:

    def test_panel_x_uri_applied_to_first_only(self):
        t = np.zeros(3)
        specs = multi_signal_specs(
            [
                SignalSpec(label="A", y=np.zeros(3)),
                SignalSpec(label="B", y=np.zeros(3)),
                SignalSpec(label="C", y=np.zeros(3)),
            ],
            default_x=t,
            x_series_uri="dyn:Time",
        )
        assert specs[0].x_series_uri == "dyn:Time"
        assert specs[1].x_series_uri is None
        assert specs[2].x_series_uri is None

    def test_panel_y_uri_applied_to_first_only_when_no_override(self):
        t = np.zeros(3)
        specs = multi_signal_specs(
            [
                SignalSpec(label="A", y=np.zeros(3)),
                SignalSpec(label="B", y=np.zeros(3)),
            ],
            default_x=t,
            y_series_uri="dyn:Stress",
        )
        assert specs[0].y_series_uri == "dyn:Stress"
        assert specs[1].y_series_uri is None

    def test_per_signal_y_uri_overrides_panel_uri_on_first(self):
        t = np.zeros(3)
        specs = multi_signal_specs(
            [
                SignalSpec(label="A", y=np.zeros(3), y_series_uri="dyn:TrueStress"),
                SignalSpec(label="B", y=np.zeros(3)),
            ],
            default_x=t,
            y_series_uri="dyn:Stress",
        )
        # Per-signal URI wins for trace 0
        assert specs[0].y_series_uri == "dyn:TrueStress"
        assert specs[1].y_series_uri is None

    def test_per_signal_y_uri_on_later_trace_wins(self):
        t = np.zeros(3)
        specs = multi_signal_specs(
            [
                SignalSpec(label="A", y=np.zeros(3)),
                SignalSpec(label="B", y=np.zeros(3), y_series_uri="dyn:Velocity"),
            ],
            default_x=t,
            y_series_uri="dyn:Stress",
        )
        assert specs[0].y_series_uri == "dyn:Stress"
        assert specs[1].y_series_uri == "dyn:Velocity"


# ============================================================================
# Style + uncertainty round-trip
# ============================================================================

class TestStyleAndUncertainty:

    def test_style_fields_round_trip(self):
        t = np.zeros(3)
        specs = multi_signal_specs([
            SignalSpec(
                label="A", y=np.zeros(3), x=t,
                color="red", linestyle="--", linewidth=2.5, alpha=0.5,
            )
        ])
        assert specs[0].style == {
            "color": "red", "linestyle": "--", "linewidth": 2.5, "alpha": 0.5,
        }
        assert specs[0].label == "A"

    def test_color_none_passed_through(self):
        t = np.zeros(3)
        specs = multi_signal_specs([SignalSpec(label="A", y=np.zeros(3), x=t)])
        assert specs[0].style["color"] is None

    def test_uncertainty_tuple_round_trips(self):
        t = np.zeros(3)
        lo, hi = np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])
        specs = multi_signal_specs([
            SignalSpec(label="A", y=np.zeros(3), x=t, uncertainty=(lo, hi)),
        ])
        result_lo, result_hi = specs[0].uncertainty
        np.testing.assert_array_equal(result_lo, lo)
        np.testing.assert_array_equal(result_hi, hi)

    def test_uncertainty_style_is_copied_not_aliased(self):
        """Per-trace defensive copy: mutating the input dict after build
        does not leak into the resulting TraceSpec."""
        t = np.zeros(3)
        style = {"color": "blue", "alpha": 0.2}
        specs = multi_signal_specs([
            SignalSpec(label="A", y=np.zeros(3), x=t, uncertainty_style=style)
        ])
        style["color"] = "POISON"
        assert specs[0].uncertainty_style == {"color": "blue", "alpha": 0.2}

    def test_uncertainty_style_none_yields_empty_dict(self):
        t = np.zeros(3)
        specs = multi_signal_specs([
            SignalSpec(label="A", y=np.zeros(3), x=t),
        ])
        assert specs[0].uncertainty_style == {}


# ============================================================================
# Output type
# ============================================================================

class TestOutputType:

    def test_returns_list_of_trace_spec(self):
        t = np.zeros(3)
        specs = multi_signal_specs([SignalSpec(label="A", y=np.zeros(3), x=t)])
        assert isinstance(specs, list)
        assert isinstance(specs[0], TraceSpec)

    def test_preserves_signal_order(self):
        t = np.zeros(3)
        labels = ["alpha", "beta", "gamma", "delta"]
        specs = multi_signal_specs(
            [SignalSpec(label=l, y=np.zeros(3)) for l in labels],
            default_x=t,
        )
        assert [s.label for s in specs] == labels
