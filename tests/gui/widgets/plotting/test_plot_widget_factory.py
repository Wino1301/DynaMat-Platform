"""Unit tests for dynamat.gui.widgets.plotting.plot_widget_factory.

The factory resolves the desired backend in this priority order:

    1. explicit ``backend`` kwarg
    2. ``Config.PLOT_BACKEND``
    3. matplotlib fallback (always available)

Plotly transparently falls back to matplotlib when ``plotly`` or
``PyQtWebEngine`` is missing — the user-facing call always succeeds.

Validates that:
- ``create_plot_widget`` constructs ``MatplotlibPlotWidget`` when
  ``backend='matplotlib'`` or ``Config.PLOT_BACKEND='matplotlib'``.
- ``create_plot_widget`` constructs ``PlotlyPlotWidget`` only when
  ``PLOTLY_AVAILABLE`` AND ``WEBENGINE_AVAILABLE`` are both true.
- Plotly request falls back to matplotlib when
  ``PLOTLY_AVAILABLE`` is false, when ``WEBENGINE_AVAILABLE`` is
  false, and when the plotly submodule import itself raises.
- Backend strings are case-insensitive.
- Explicit ``backend`` argument overrides ``Config.PLOT_BACKEND``.
- All keyword arguments (``figsize``, ``show_toolbar``, ``parent``,
  ``config``) round-trip to the constructed widget.
- ``get_available_backends`` always lists ``'matplotlib'`` and
  conditionally lists ``'plotly'`` only when both flags are true.
- ``is_backend_available`` returns ``True`` for matplotlib
  unconditionally, ``True`` for plotly only when both flags are
  true, and ``False`` for unknown backends.

The factory is exercised without instantiating real Qt widgets:
``MatplotlibPlotWidget`` and ``PlotlyPlotWidget`` are replaced on
their submodules with lightweight spy classes that record the
kwargs they were called with.
"""

import importlib
import sys
import types

import pytest

from dynamat.config import Config
from dynamat.gui.widgets.plotting import plot_widget_factory


# ============================================================================
# Spy widget classes
# ============================================================================

class _SpyWidget:
    """Lightweight stand-in that captures all constructor args."""

    def __init__(self, ontology_manager, qudt_manager, figsize=None,
                 show_toolbar=True, parent=None, config=None):
        self.ontology_manager = ontology_manager
        self.qudt_manager = qudt_manager
        self.figsize = figsize
        self.show_toolbar = show_toolbar
        self.parent = parent
        self.config = config


class _SpyMatplotlib(_SpyWidget):
    backend_name = "matplotlib"


class _SpyPlotly(_SpyWidget):
    backend_name = "plotly"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def patch_widgets(monkeypatch):
    """Replace the two backend widget classes with spies.

    Patches both ``matplotlib_plot_widget.MatplotlibPlotWidget`` (always
    imported lazily inside the factory) and inserts a synthetic
    ``plotly_plot_widget`` module so plotly-availability flags can be
    toggled per-test without requiring plotly + PyQtWebEngine on the
    test machine.
    """
    # Patch matplotlib widget on its real submodule
    from dynamat.gui.widgets.plotting import matplotlib_plot_widget
    monkeypatch.setattr(matplotlib_plot_widget, "MatplotlibPlotWidget", _SpyMatplotlib)

    # Inject a synthetic plotly_plot_widget submodule
    mod_name = "dynamat.gui.widgets.plotting.plotly_plot_widget"
    fake = types.ModuleType(mod_name)
    fake.PlotlyPlotWidget = _SpyPlotly
    fake.PLOTLY_AVAILABLE = True
    fake.WEBENGINE_AVAILABLE = True
    monkeypatch.setitem(sys.modules, mod_name, fake)
    return fake


@pytest.fixture
def stub_managers():
    """Lightweight sentinels — the factory never reads any attributes."""
    return object(), object()


# ============================================================================
# Default backend dispatch (Config.PLOT_BACKEND)
# ============================================================================

class TestConfigDefault:
    """Without an explicit ``backend`` kwarg, the factory honours
    ``Config.PLOT_BACKEND``."""

    def test_default_config_returns_matplotlib(self, patch_widgets, stub_managers, monkeypatch):
        monkeypatch.setattr(Config, "PLOT_BACKEND", "matplotlib")
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm)
        assert isinstance(widget, _SpyMatplotlib)

    def test_config_plotly_returns_plotly_when_available(self, patch_widgets, stub_managers, monkeypatch):
        monkeypatch.setattr(Config, "PLOT_BACKEND", "plotly")
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm)
        assert isinstance(widget, _SpyPlotly)


# ============================================================================
# Explicit backend overrides Config
# ============================================================================

class TestExplicitOverride:
    """Explicit ``backend`` kwarg trumps ``Config.PLOT_BACKEND``."""

    def test_explicit_matplotlib_wins_over_plotly_config(self, patch_widgets, stub_managers, monkeypatch):
        monkeypatch.setattr(Config, "PLOT_BACKEND", "plotly")
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm, backend="matplotlib")
        assert isinstance(widget, _SpyMatplotlib)

    def test_explicit_plotly_wins_over_matplotlib_config(self, patch_widgets, stub_managers, monkeypatch):
        monkeypatch.setattr(Config, "PLOT_BACKEND", "matplotlib")
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm, backend="plotly")
        assert isinstance(widget, _SpyPlotly)


# ============================================================================
# Case-insensitive backend strings
# ============================================================================

class TestCaseInsensitivity:
    """Backend strings should normalise to lower case."""

    @pytest.mark.parametrize("value", ["MATPLOTLIB", "Matplotlib", "mAtPlOtLiB"])
    def test_case_insensitive_matplotlib(self, patch_widgets, stub_managers, value):
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm, backend=value)
        assert isinstance(widget, _SpyMatplotlib)

    @pytest.mark.parametrize("value", ["PLOTLY", "Plotly", "PlOtLy"])
    def test_case_insensitive_plotly(self, patch_widgets, stub_managers, value):
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm, backend=value)
        assert isinstance(widget, _SpyPlotly)


# ============================================================================
# Graceful plotly → matplotlib fallback
# ============================================================================

class TestPlotlyFallback:
    """Plotly requests fall back to matplotlib on any availability miss."""

    def test_plotly_unavailable_falls_back_to_matplotlib(self, patch_widgets, stub_managers):
        patch_widgets.PLOTLY_AVAILABLE = False
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm, backend="plotly")
        assert isinstance(widget, _SpyMatplotlib)

    def test_webengine_unavailable_falls_back_to_matplotlib(self, patch_widgets, stub_managers):
        patch_widgets.WEBENGINE_AVAILABLE = False
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm, backend="plotly")
        assert isinstance(widget, _SpyMatplotlib)

    def test_plotly_import_error_falls_back_to_matplotlib(self, stub_managers, monkeypatch):
        """Patch matplotlib but remove plotly entirely — factory should still succeed."""
        from dynamat.gui.widgets.plotting import matplotlib_plot_widget
        monkeypatch.setattr(matplotlib_plot_widget, "MatplotlibPlotWidget", _SpyMatplotlib)

        mod_name = "dynamat.gui.widgets.plotting.plotly_plot_widget"
        # Inject a module whose attribute access raises ImportError on the names the factory reads
        broken = types.ModuleType(mod_name)

        def _raise(*_a, **_kw):
            raise ImportError("plotly missing")

        broken.__getattr__ = lambda name: (_ for _ in ()).throw(ImportError(f"no {name}"))
        monkeypatch.setitem(sys.modules, mod_name, broken)

        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm, backend="plotly")
        assert isinstance(widget, _SpyMatplotlib)


# ============================================================================
# Keyword argument forwarding
# ============================================================================

class TestKwargForwarding:
    """All forwardable kwargs must reach the constructed widget."""

    def test_managers_forwarded(self, patch_widgets, stub_managers):
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm, backend="matplotlib")
        assert widget.ontology_manager is om
        assert widget.qudt_manager is qm

    def test_figsize_forwarded(self, patch_widgets, stub_managers):
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm, backend="matplotlib", figsize=(7, 4))
        assert widget.figsize == (7, 4)

    def test_show_toolbar_forwarded(self, patch_widgets, stub_managers):
        om, qm = stub_managers
        widget = plot_widget_factory.create_plot_widget(om, qm, backend="matplotlib", show_toolbar=False)
        assert widget.show_toolbar is False

    def test_parent_forwarded(self, patch_widgets, stub_managers):
        om, qm = stub_managers
        sentinel = object()
        widget = plot_widget_factory.create_plot_widget(om, qm, backend="matplotlib", parent=sentinel)
        assert widget.parent is sentinel

    def test_config_forwarded(self, patch_widgets, stub_managers):
        from dynamat.gui.widgets.plotting.plotting_config import PlottingConfig
        om, qm = stub_managers
        cfg = PlottingConfig(dpi=222)
        widget = plot_widget_factory.create_plot_widget(om, qm, backend="matplotlib", config=cfg)
        assert widget.config is cfg

    def test_kwargs_forwarded_to_plotly(self, patch_widgets, stub_managers):
        om, qm = stub_managers
        sentinel_parent = object()
        widget = plot_widget_factory.create_plot_widget(
            om, qm, backend="plotly",
            figsize=(5, 5), show_toolbar=False, parent=sentinel_parent,
        )
        assert isinstance(widget, _SpyPlotly)
        assert widget.figsize == (5, 5)
        assert widget.show_toolbar is False
        assert widget.parent is sentinel_parent


# ============================================================================
# get_available_backends
# ============================================================================

class TestAvailableBackends:

    def test_matplotlib_always_listed(self, patch_widgets):
        assert "matplotlib" in plot_widget_factory.get_available_backends()

    def test_plotly_listed_when_both_flags_true(self, patch_widgets):
        backends = plot_widget_factory.get_available_backends()
        assert "plotly" in backends

    def test_plotly_omitted_when_plotly_unavailable(self, patch_widgets):
        patch_widgets.PLOTLY_AVAILABLE = False
        backends = plot_widget_factory.get_available_backends()
        assert "plotly" not in backends
        assert "matplotlib" in backends

    def test_plotly_omitted_when_webengine_unavailable(self, patch_widgets):
        patch_widgets.WEBENGINE_AVAILABLE = False
        backends = plot_widget_factory.get_available_backends()
        assert "plotly" not in backends

    def test_handles_plotly_import_error(self, monkeypatch):
        """When plotly_plot_widget cannot be imported at all, only matplotlib is listed."""
        mod_name = "dynamat.gui.widgets.plotting.plotly_plot_widget"
        broken = types.ModuleType(mod_name)
        broken.__getattr__ = lambda name: (_ for _ in ()).throw(ImportError(f"no {name}"))
        monkeypatch.setitem(sys.modules, mod_name, broken)

        backends = plot_widget_factory.get_available_backends()
        assert backends == ["matplotlib"]


# ============================================================================
# is_backend_available
# ============================================================================

class TestIsBackendAvailable:

    def test_matplotlib_always_available(self, patch_widgets):
        assert plot_widget_factory.is_backend_available("matplotlib") is True

    def test_matplotlib_case_insensitive(self, patch_widgets):
        assert plot_widget_factory.is_backend_available("MATPLOTLIB") is True
        assert plot_widget_factory.is_backend_available("Matplotlib") is True

    def test_plotly_true_when_both_flags_set(self, patch_widgets):
        assert plot_widget_factory.is_backend_available("plotly") is True

    def test_plotly_false_when_plotly_missing(self, patch_widgets):
        patch_widgets.PLOTLY_AVAILABLE = False
        assert plot_widget_factory.is_backend_available("plotly") is False

    def test_plotly_false_when_webengine_missing(self, patch_widgets):
        patch_widgets.WEBENGINE_AVAILABLE = False
        assert plot_widget_factory.is_backend_available("plotly") is False

    def test_unknown_backend_returns_false(self, patch_widgets):
        assert plot_widget_factory.is_backend_available("bokeh") is False
        assert plot_widget_factory.is_backend_available("") is False
