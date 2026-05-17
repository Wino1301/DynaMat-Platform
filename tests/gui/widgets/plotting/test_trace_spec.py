"""Unit tests for dynamat.gui.widgets.plotting.trace_spec.

``TraceSpec`` is a pure declarative dataclass — no Qt, no ontology,
no I/O — describing one trace (data + ontology URIs + styling +
optional uncertainty band) for :meth:`BasePlotWidget.plot_traces`.

Validates that:
- ``x`` and ``y`` are required positional/keyword fields; omitting
  either raises ``TypeError`` at construction.
- Every optional field defaults to ``None`` except the two dict
  fields, which default to *fresh* empty dicts (guards against the
  mutable-default-argument antipattern via ``field(default_factory=dict)``).
- Each field round-trips its value on explicit override — URI strings,
  numpy arrays, the ``(y_low, y_high)`` uncertainty tuple, styling
  dicts.
- The instance stores ``x`` and ``y`` as the original array objects
  (no defensive copy) — pins the "thin wrapper" contract the
  downstream backends rely on.
- ``style`` and ``uncertainty_style`` are independent per-instance
  dicts; mutating one instance's dict does not leak to other
  instances or to the class default.
"""

import numpy as np
import pytest

from dynamat.gui.widgets.plotting.trace_spec import TraceSpec


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def xy() -> tuple[np.ndarray, np.ndarray]:
    """Small representative trace data."""
    return np.linspace(0.0, 1.0, 10), np.linspace(0.0, 100.0, 10)


# ============================================================================
# Construction — required fields
# ============================================================================

class TestRequiredFields:
    """``x`` and ``y`` are not optional."""

    def test_minimal_construction_with_x_y(self, xy):
        x, y = xy
        spec = TraceSpec(x=x, y=y)
        assert spec.x is x
        assert spec.y is y

    def test_missing_x_raises_type_error(self, xy):
        _, y = xy
        with pytest.raises(TypeError):
            TraceSpec(y=y)  # type: ignore[call-arg]

    def test_missing_y_raises_type_error(self, xy):
        x, _ = xy
        with pytest.raises(TypeError):
            TraceSpec(x=x)  # type: ignore[call-arg]


# ============================================================================
# Default values for optional fields
# ============================================================================

class TestDefaults:
    """Every optional field's default at construction time."""

    def test_x_series_uri_defaults_to_none(self, xy):
        x, y = xy
        assert TraceSpec(x=x, y=y).x_series_uri is None

    def test_y_series_uri_defaults_to_none(self, xy):
        x, y = xy
        assert TraceSpec(x=x, y=y).y_series_uri is None

    def test_x_unit_uri_defaults_to_none(self, xy):
        x, y = xy
        assert TraceSpec(x=x, y=y).x_unit_uri is None

    def test_y_unit_uri_defaults_to_none(self, xy):
        x, y = xy
        assert TraceSpec(x=x, y=y).y_unit_uri is None

    def test_label_defaults_to_none(self, xy):
        x, y = xy
        assert TraceSpec(x=x, y=y).label is None

    def test_analysis_method_defaults_to_none(self, xy):
        x, y = xy
        assert TraceSpec(x=x, y=y).analysis_method is None

    def test_style_defaults_to_empty_dict(self, xy):
        x, y = xy
        assert TraceSpec(x=x, y=y).style == {}

    def test_uncertainty_defaults_to_none(self, xy):
        x, y = xy
        assert TraceSpec(x=x, y=y).uncertainty is None

    def test_uncertainty_style_defaults_to_empty_dict(self, xy):
        x, y = xy
        assert TraceSpec(x=x, y=y).uncertainty_style == {}


# ============================================================================
# Mutable-default-argument antipattern guards
# ============================================================================

class TestPerInstanceDicts:
    """``field(default_factory=dict)`` must give each instance a fresh dict."""

    def test_style_is_independent_per_instance(self, xy):
        x, y = xy
        a = TraceSpec(x=x, y=y)
        b = TraceSpec(x=x, y=y)
        a.style["color"] = "red"
        assert b.style == {}

    def test_uncertainty_style_is_independent_per_instance(self, xy):
        x, y = xy
        a = TraceSpec(x=x, y=y)
        b = TraceSpec(x=x, y=y)
        a.uncertainty_style["alpha"] = 0.2
        assert b.uncertainty_style == {}


# ============================================================================
# Field overrides
# ============================================================================

class TestFieldOverrides:
    """Every field round-trips its value when explicitly set."""

    def test_x_series_uri_override(self, xy):
        x, y = xy
        spec = TraceSpec(x=x, y=y, x_series_uri="dyn:Strain")
        assert spec.x_series_uri == "dyn:Strain"

    def test_y_series_uri_override(self, xy):
        x, y = xy
        spec = TraceSpec(x=x, y=y, y_series_uri="dyn:Stress")
        assert spec.y_series_uri == "dyn:Stress"

    def test_x_unit_uri_override(self, xy):
        x, y = xy
        spec = TraceSpec(x=x, y=y, x_unit_uri="unit:MilliM_PER_MilliM")
        assert spec.x_unit_uri == "unit:MilliM_PER_MilliM"

    def test_y_unit_uri_override(self, xy):
        x, y = xy
        spec = TraceSpec(x=x, y=y, y_unit_uri="unit:GigaPA")
        assert spec.y_unit_uri == "unit:GigaPA"

    def test_label_override(self, xy):
        x, y = xy
        spec = TraceSpec(x=x, y=y, label="1-wave")
        assert spec.label == "1-wave"

    def test_analysis_method_override(self, xy):
        x, y = xy
        spec = TraceSpec(x=x, y=y, analysis_method="3-wave")
        assert spec.analysis_method == "3-wave"

    def test_style_override(self, xy):
        x, y = xy
        style = {"color": "blue", "linewidth": 2.0, "linestyle": "--"}
        spec = TraceSpec(x=x, y=y, style=style)
        assert spec.style == style

    def test_uncertainty_tuple_stored(self, xy):
        x, y = xy
        lo = y * 0.95
        hi = y * 1.05
        spec = TraceSpec(x=x, y=y, uncertainty=(lo, hi))
        assert spec.uncertainty is not None
        np.testing.assert_array_equal(spec.uncertainty[0], lo)
        np.testing.assert_array_equal(spec.uncertainty[1], hi)

    def test_uncertainty_style_override(self, xy):
        x, y = xy
        u_style = {"color": "blue", "alpha": 0.12, "label": "±5%"}
        spec = TraceSpec(x=x, y=y, uncertainty_style=u_style)
        assert spec.uncertainty_style == u_style


# ============================================================================
# Reference semantics
# ============================================================================

class TestArrayReferenceSemantics:
    """``x`` / ``y`` are stored as the original arrays (no defensive copy)."""

    def test_x_stored_by_reference(self, xy):
        x, y = xy
        spec = TraceSpec(x=x, y=y)
        assert spec.x is x

    def test_y_stored_by_reference(self, xy):
        x, y = xy
        spec = TraceSpec(x=x, y=y)
        assert spec.y is y

    def test_uncertainty_arrays_stored_by_reference(self, xy):
        x, y = xy
        lo = y * 0.95
        hi = y * 1.05
        spec = TraceSpec(x=x, y=y, uncertainty=(lo, hi))
        assert spec.uncertainty[0] is lo
        assert spec.uncertainty[1] is hi
