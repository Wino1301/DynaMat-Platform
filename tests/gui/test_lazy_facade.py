"""Tests for the lazy :pep:`562` facades on ``dynamat.gui`` and
``dynamat.gui.parsers``.

Python executes a package's ``__init__`` before any of its submodules,
so an eager facade on ``dynamat.gui`` meant that importing
``dynamat.gui.parsers.rdf_core`` — a pure-rdflib helper with no Qt in
its own import graph — pulled in the entire desktop application and, as
a side effect of :mod:`dynamat.gui.widgets.plotting.matplotlib_plot_widget`,
called ``matplotlib.use("QtAgg")``.  Headless consumers
(``models.calibration.io.ttl_writer``, ``mechanical.shpb.io``,
``ontology.query.reference_check``) and every JC-PINN notebook paid that
cost, and the backend flip sent notebook figures to detached Qt windows.

Each test that cares about import side effects runs in a **subprocess**:
import state is process-global and the pytest session has almost
certainly already imported the GUI by the time this module runs, so an
in-process assertion would be meaningless.

Validates that:
- Importing ``dynamat.gui.parsers.rdf_core`` does not flip matplotlib's
  backend, does not import the plotting widget or PyQt6 at all, and
  loads only a small number of ``dynamat.gui`` modules.
- The same holds for the three headless entry points the notebooks use
  (``models.calibration.pinn``, ``models.calibration.fit``,
  ``ontology``).
- Every name in each facade's ``__all__`` still resolves, so laziness
  did not silently drop a re-export.
- Subpackages resolve as attributes and are the real modules.
- Unknown attributes still raise ``AttributeError`` rather than
  ``ImportError`` or ``KeyError``.
- Each GUI subpackage imports standalone, in any order.  This is the
  regression guard for the two import cycles the eager facade used to
  mask: ``dependencies.widget_values`` -> ``widgets.base`` ->
  ``base_wizard_page`` -> ``dependencies.widget_values``, and the same
  loop reaching ``shpb.pages.equipment_page`` -> ``dependencies``.
  Both are now broken by call-time imports; importing
  ``dynamat.gui.dependencies`` first would fail again if either is
  restored to module scope.
- ``dynamat.gui.widgets.plotting`` is lazy for the same reason one
  level down: it sits on the *startup* path (``specimen_form`` ->
  ``widgets`` -> ``forms`` -> ``base`` -> ``base_wizard_page`` ->
  ``plotting``), and its eager facade pulled matplotlib, plotly and —
  via ``aggregate_band`` -> ``dynamat.analysis`` — pandas before the
  main window could paint, for a stack the landing screen never draws
  with.  The backend-heavy submodules must stay unimported until a
  caller actually asks for a plotting symbol.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest


def _run(code: str) -> subprocess.CompletedProcess:
    """Execute *code* in a fresh interpreter with a non-Qt backend.

    ``MPLBACKEND`` is set to the inline backend so that a QtAgg reading
    can only come from application code calling ``matplotlib.use``,
    never from matplotlib's own environment-based default.
    """
    import os

    env = dict(
        os.environ,
        MPLBACKEND="module://matplotlib_inline.backend_inline",
        PYTHONIOENCODING="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True, text=True, env=env,
    )


def _run_ok(code: str) -> str:
    result = _run(code)
    assert result.returncode == 0, f"subprocess failed:\n{result.stderr[-2000:]}"
    return result.stdout.strip()


#: Headless entry points that must not drag the GUI plotting stack in.
_HEADLESS_IMPORTS = [
    pytest.param("from dynamat.gui.parsers.rdf_core import create_quantity_value",
                 id="rdf_core"),
    pytest.param("from dynamat.models.calibration.pinn import TrainingConfig",
                 id="calibration.pinn"),
    pytest.param("from dynamat.models.calibration.fit import fit_parameters",
                 id="calibration.fit"),
    pytest.param("from dynamat.ontology import OntologyManager",
                 id="ontology"),
    pytest.param("from dynamat.mechanical.shpb.io.results_graph_builder import *",
                 id="shpb.io"),
]


class TestHeadlessImportsStayHeadless:
    """The behaviour the notebooks depend on."""

    @pytest.mark.parametrize("import_stmt", _HEADLESS_IMPORTS)
    def test_backend_is_not_flipped(self, import_stmt):
        """No headless import may call matplotlib.use("QtAgg").

        This is the defect that sent notebook figures to detached Qt
        windows: the backend is process-global, so one transitive
        import of the plotting widget silently rebound every later
        ``plt.subplots`` in the session.
        """
        out = _run_ok(f"""
            import matplotlib
            {import_stmt}
            print(matplotlib.get_backend())
        """)
        assert "qt" not in out.lower(), f"backend flipped to {out!r}"

    @pytest.mark.parametrize("import_stmt", _HEADLESS_IMPORTS)
    def test_plotting_widget_is_not_imported(self, import_stmt):
        """The module whose import-time side effect sets QtAgg."""
        out = _run_ok(f"""
            import sys
            {import_stmt}
            print("dynamat.gui.widgets.plotting.matplotlib_plot_widget" in sys.modules)
        """)
        assert out == "False"

    @pytest.mark.parametrize("import_stmt", _HEADLESS_IMPORTS)
    def test_pyqt_is_not_imported(self, import_stmt):
        """No headless path may need a GUI toolkit installed at all.

        Stricter than the backend check, and only achievable after
        SHACL validation moved out of ``gui.core.form_validator`` into
        ``ontology.validation``: while ``ontology/__init__`` re-exported
        the validator from the GUI package, importing anything from
        ``dynamat.ontology`` loaded ``gui.core`` and therefore PyQt6.
        """
        out = _run_ok(f"""
            import sys
            {import_stmt}
            print(any(m.startswith("PyQt6") for m in sys.modules))
        """)
        assert out == "False"

    def test_rdf_core_loads_few_gui_modules(self):
        """Guards the facade against re-eagering by accident.

        Before the lazy facades this was 144 modules; the bound is
        deliberately loose so that ordinary refactors do not trip it,
        while a re-eagered ``__init__`` still would.
        """
        out = _run_ok("""
            import sys
            from dynamat.gui.parsers.rdf_core import create_quantity_value
            print(sum(1 for m in sys.modules if m.startswith("dynamat.gui")))
        """)
        assert int(out) < 30, f"{out} dynamat.gui modules loaded for a pure-rdflib helper"


class TestFacadeStillResolves:
    """Laziness must not drop a re-export."""

    @pytest.mark.parametrize("module", ["dynamat.gui", "dynamat.gui.parsers"])
    def test_every_name_in_all_resolves(self, module):
        out = _run_ok(f"""
            import importlib
            mod = importlib.import_module("{module}")
            missing = [n for n in mod.__all__ if not hasattr(mod, n)]
            print(missing)
        """)
        assert out == "[]", f"unresolvable names in {module}.__all__: {out}"

    def test_from_import_works(self):
        out = _run_ok("""
            from dynamat.gui import DynaMatApp, OntologyFormBuilder, QuantityValueWidget, core
            print(DynaMatApp.__name__, OntologyFormBuilder.__name__,
                  QuantityValueWidget.__name__, core.__name__)
        """)
        assert out == (
            "DynaMatApp OntologyFormBuilder QuantityValueWidget dynamat.gui.core"
        )

    def test_parsers_from_import_works(self):
        out = _run_ok("""
            from dynamat.gui.parsers import InstanceWriter, rdf_core
            print(InstanceWriter.__name__, rdf_core.__name__)
        """)
        assert out == "InstanceWriter dynamat.gui.parsers.rdf_core"

    @pytest.mark.parametrize("module", ["dynamat.gui", "dynamat.gui.parsers"])
    def test_dir_lists_the_public_api(self, module):
        out = _run_ok(f"""
            import importlib
            mod = importlib.import_module("{module}")
            print(sorted(mod.__all__) == dir(mod))
        """)
        assert out == "True"

    @pytest.mark.parametrize("module", ["dynamat.gui", "dynamat.gui.parsers"])
    def test_unknown_attribute_raises_attribute_error(self, module):
        out = _run_ok(f"""
            import importlib
            mod = importlib.import_module("{module}")
            try:
                mod.NoSuchThing
                print("NO RAISE")
            except AttributeError:
                print("AttributeError")
        """)
        assert out == "AttributeError"

    def test_repeated_access_is_cached(self):
        """``__getattr__`` caches into globals(), so it runs once."""
        out = _run_ok("""
            import dynamat.gui as g
            first = g.WidgetFactory
            print(first is g.WidgetFactory and "WidgetFactory" in vars(g))
        """)
        assert out == "True"


#: Plotting submodules that own the expensive third-party imports.
#: ``matplotlib_plot_widget`` also calls ``matplotlib.use("QtAgg")`` at
#: import time; ``aggregate_band`` reaches pandas via ``dynamat.analysis``.
_HEAVY_PLOTTING_SUBMODULES = [
    "dynamat.gui.widgets.plotting.matplotlib_plot_widget",
    "dynamat.gui.widgets.plotting.aggregate_band",
    "dynamat.gui.widgets.plotting.plotly_plot_widget",
    "dynamat.gui.widgets.plotting.residual_overlay",
]


class TestPlottingFacadeIsLazy:
    """``widgets.plotting`` must cost nothing until something plots.

    Asserted against the *plotting submodules* rather than against
    ``"pandas" in sys.modules``: other eager importers outside this
    package (``widgets.base.raw_data_loader.data_file_widget`` ->
    pandas, ``widgets.analysis.shpb`` -> scipy) still pull those
    third-party packages in, so a top-level package assertion would
    fail for reasons that have nothing to do with this facade.
    """

    def test_importing_the_package_loads_no_backend_submodule(self):
        out = _run_ok("""
            import sys
            import dynamat.gui.widgets.plotting  # noqa
            heavy = [m for m in sys.modules
                     if m.startswith("dynamat.gui.widgets.plotting.")]
            print(sorted(heavy))
        """)
        for mod in _HEAVY_PLOTTING_SUBMODULES:
            assert mod not in out, f"{mod} imported eagerly by the facade"

    def test_importing_the_package_does_not_flip_the_backend(self):
        """``matplotlib_plot_widget`` calls ``matplotlib.use("QtAgg")``."""
        out = _run_ok("""
            import matplotlib
            import dynamat.gui.widgets.plotting  # noqa
            print(matplotlib.get_backend())
        """)
        assert "qt" not in out.lower(), f"backend flipped to {out!r}"

    def test_base_wizard_page_import_stays_plot_free(self):
        """The startup path reaches this module; it must not force a backend.

        ``BaseWizardPage`` is the base class of every wizard page, so a
        module-level ``from ..plotting import create_plot_widget`` here
        put matplotlib on every launch.  The import now lives in
        ``_create_plot``.
        """
        out = _run_ok("""
            import sys
            import dynamat.gui.widgets.base.base_wizard_page  # noqa
            print("dynamat.gui.widgets.plotting.matplotlib_plot_widget" in sys.modules)
        """)
        assert out == "False"

    def test_every_name_in_all_resolves(self):
        out = _run_ok("""
            import dynamat.gui.widgets.plotting as p
            print([n for n in p.__all__ if not hasattr(p, n)])
        """)
        assert out == "[]", f"unresolvable names in plotting.__all__: {out}"

    def test_dir_lists_the_public_api(self):
        out = _run_ok("""
            import dynamat.gui.widgets.plotting as p
            print(sorted(p.__all__) == dir(p))
        """)
        assert out == "True"

    def test_unknown_attribute_raises_attribute_error(self):
        out = _run_ok("""
            import dynamat.gui.widgets.plotting as p
            try:
                p.NoSuchThing
                print("NO RAISE")
            except AttributeError:
                print("AttributeError")
        """)
        assert out == "AttributeError"

    def test_repeated_access_is_cached(self):
        out = _run_ok("""
            import dynamat.gui.widgets.plotting as p
            first = p.create_plot_widget
            print(first is p.create_plot_widget and "create_plot_widget" in vars(p))
        """)
        assert out == "True"

    def test_resolving_a_symbol_imports_only_its_own_submodule(self):
        """Asking for the factory must not drag the matplotlib adapter."""
        out = _run_ok("""
            import sys
            import dynamat.gui.widgets.plotting as p
            p.create_plot_widget
            print("dynamat.gui.widgets.plotting.aggregate_band" in sys.modules)
        """)
        assert out == "False"

    def test_plotly_widget_keeps_its_optional_contract(self):
        """An unimportable backend submodule must resolve to ``None``.

        Consumers branch on ``if PlotlyPlotWidget is None``; the eager
        facade guaranteed that with a ``try/except ImportError`` around
        the import, and ``__getattr__`` has to reproduce it.

        The failure is injected at ``importlib.import_module`` rather
        than by stubbing ``plotly``: ``plotly_plot_widget`` already
        guards its own ``import plotly`` in a try/except, so the module
        imports fine without plotly installed and stubbing it would
        prove nothing about this facade.
        """
        out = _run_ok("""
            import importlib
            import dynamat.gui.widgets.plotting as p

            real = importlib.import_module
            def boom(name, package=None):
                if name.endswith("plotly_plot_widget"):
                    raise ImportError("simulated missing backend")
                return real(name, package)
            importlib.import_module = boom

            v = p.PlotlyPlotWidget
            print("None" if v is None else v.__name__)
        """)
        assert out == "None", f"expected None for a missing backend, got {out!r}"

    def test_a_genuinely_missing_symbol_still_raises(self):
        """The optional-``None`` path must not swallow real typos.

        Only names in ``_OPTIONAL`` degrade to ``None``; everything else
        raises, so a mistyped import fails loudly instead of silently
        binding ``None`` and blowing up later at the call site.
        """
        out = _run_ok("""
            import dynamat.gui.widgets.plotting as p
            try:
                p.MatplotlibPlotWidgett
                print("NO RAISE")
            except AttributeError:
                print("AttributeError")
        """)
        assert out == "AttributeError"


class TestSubpackagesImportStandalone:
    """Regression guard for the cycles the eager facade used to mask."""

    @pytest.mark.parametrize("import_stmt", [
        pytest.param("from dynamat.gui.dependencies import DependencyManager",
                     id="dependencies-first"),
        pytest.param("from dynamat.gui.core import WidgetFactory", id="core-first"),
        pytest.param("from dynamat.gui.builders import OntologyFormBuilder",
                     id="builders-first"),
        pytest.param("from dynamat.gui.widgets import QuantityValueWidget",
                     id="widgets-first"),
        pytest.param("from dynamat.gui.main_window import MainWindow",
                     id="main_window-first"),
        pytest.param("from dynamat.gui.parsers.rdf_core import save_graph",
                     id="rdf_core-first"),
    ])
    def test_import_order_is_free(self, import_stmt):
        """Any subpackage may be the first ``dynamat.gui`` import.

        ``dependencies-first`` is the one that actually failed: it walks
        ``widget_values`` -> ``widgets.base`` and back into a
        half-initialised ``dependencies``.
        """
        out = _run_ok(f"""
            {import_stmt}
            print("ok")
        """)
        assert out == "ok"
