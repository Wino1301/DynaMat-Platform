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

Each test that cares about import side effects needs a **subprocess**:
import state is process-global and the pytest session has almost
certainly already imported the GUI by the time this module runs, so an
in-process assertion would be meaningless.

Subprocesses are *probes*, not tests
------------------------------------
Spawning one interpreter per assertion made this the second-slowest file
in the suite (41 spawns, ~100 s), and under ``--dist loadfile`` the
slowest file sets the whole suite's wall-clock floor.  The interpreters
are now **scenario-scoped**: one fresh interpreter per distinct import
situation, emitting every observation that situation supports as a JSON
record, with the tests asserting against those records.  15 spawns cover
the same 41 assertions, and they run concurrently — measured ~100 s to
~11 s with no change to what is asserted.

A scenario may only batch observations that cannot perturb each other.
Two orderings are load-bearing inside :data:`_PLOTTING_PROBE` and are
commented there: resolving a lazy name imports its submodule, so every
"was X imported?" reading must be taken before any name is resolved, and
the ``__all__`` sweep — which resolves *everything* — has to run last.
``__dir__`` on both facades returns ``sorted(__all__)`` rather than the
module ``globals()``, so the ``dir()`` readings are order-independent.
Scenarios whose whole point is a pristine interpreter (the headless
imports, the import-order guards) are never batched with anything.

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

import json
import os
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor

import pytest

#: Concurrent probe interpreters.  Each imports some part of dynamat, so
#: this trades memory for wall time; 4 keeps the burst well inside a
#: single xdist worker's share of the box while hiding almost all of the
#: serial spawn cost.
_PROBE_CONCURRENCY = 4

#: Per-probe ceiling.  A probe is a bare import plus a few attribute
#: reads; anything approaching this is a hang, not slow work.
_PROBE_TIMEOUT_S = 300


def _run(code: str) -> subprocess.CompletedProcess:
    """Execute *code* in a fresh interpreter with a non-Qt backend.

    ``MPLBACKEND`` is pinned to ``agg`` so that a QtAgg reading can only
    come from application code calling ``matplotlib.use``, never from
    matplotlib's own environment-based default.  ``agg`` rather than the
    Jupyter inline backend this used until 2026-09-19: inline lives in
    ``matplotlib_inline``, which arrives with ipykernel in a notebook
    environment but is no dependency of this package, so on a plain
    ``pip install -e .[test]`` (CI) matplotlib rejected the value at import
    and every probe died before observing anything.  ``agg`` ships inside
    matplotlib and the assertions only need "not Qt".
    """
    env = dict(
        os.environ,
        MPLBACKEND="agg",
        PYTHONIOENCODING="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True, text=True, env=env, timeout=_PROBE_TIMEOUT_S,
    )


# ============================================================================
# Probe scripts
# ============================================================================

#: Headless entry points that must not drag the GUI plotting stack in.
#: ``id`` -> import statement; each gets its own pristine interpreter.
_HEADLESS_IMPORTS = {
    "rdf_core": "from dynamat.gui.parsers.rdf_core import create_quantity_value",
    "calibration.pinn": "from dynamat.models.calibration.pinn import TrainingConfig",
    "calibration.fit": "from dynamat.models.calibration.fit import fit_parameters",
    "ontology": "from dynamat.ontology import OntologyManager",
    "shpb.io": "from dynamat.mechanical.shpb.io.results_graph_builder import *",
}


def _headless_probe(import_stmt: str) -> str:
    """Every reading a single headless import supports, in one interpreter.

    ``matplotlib`` is imported *before* the statement under test so that
    a QtAgg reading can only come from the import itself.  It pulls in
    neither PyQt6 nor any ``dynamat`` module, so it cannot disturb the
    other three readings.
    """
    return f"""
        import json, sys
        import matplotlib
        {import_stmt}
        print(json.dumps({{
            "backend": matplotlib.get_backend(),
            "plot_widget_imported":
                "dynamat.gui.widgets.plotting.matplotlib_plot_widget" in sys.modules,
            "pyqt_imported": any(m.startswith("PyQt6") for m in sys.modules),
            "gui_modules": sum(1 for m in sys.modules if m.startswith("dynamat.gui")),
        }}))
    """


#: The ``dynamat.gui`` / ``dynamat.gui.parsers`` facade contract.  Safe to
#: batch: every reading below is either a ``__dir__`` call (which returns
#: ``sorted(__all__)``, not ``globals()``) or a name resolution, and name
#: resolution is idempotent.  The two ``__all__`` sweeps resolve every
#: lazy name, so they run last out of habit rather than necessity.
_FACADE_PROBE = """
    import json, importlib
    res = {}

    gui = importlib.import_module("dynamat.gui")
    parsers = importlib.import_module("dynamat.gui.parsers")

    res["gui_dir_ok"] = sorted(gui.__all__) == dir(gui)
    res["parsers_dir_ok"] = sorted(parsers.__all__) == dir(parsers)

    for label, mod in (("gui", gui), ("parsers", parsers)):
        try:
            mod.NoSuchThing
            res[label + "_unknown"] = "NO RAISE"
        except AttributeError:
            res[label + "_unknown"] = "AttributeError"

    first = gui.WidgetFactory
    res["cached"] = bool(first is gui.WidgetFactory and "WidgetFactory" in vars(gui))

    from dynamat.gui import DynaMatApp, OntologyFormBuilder, QuantityValueWidget, core
    res["from_import"] = " ".join([
        DynaMatApp.__name__, OntologyFormBuilder.__name__,
        QuantityValueWidget.__name__, core.__name__,
    ])

    from dynamat.gui.parsers import InstanceWriter, rdf_core
    res["parsers_from_import"] = " ".join([InstanceWriter.__name__, rdf_core.__name__])

    res["gui_missing"] = [n for n in gui.__all__ if not hasattr(gui, n)]
    res["parsers_missing"] = [n for n in parsers.__all__ if not hasattr(parsers, n)]

    print(json.dumps(res))
"""

#: The ``widgets.plotting`` facade.  **Order is load-bearing here.**
#: Resolving a lazy name imports its submodule, so the "what got
#: imported?" readings have to be taken while the interpreter is still
#: pristine, and the ``__all__`` sweep -- which resolves every name and
#: therefore imports every backend -- has to come last.
_PLOTTING_PROBE = """
    import json, sys
    res = {}

    # -- pristine: nothing resolved yet ------------------------------------
    import matplotlib
    import dynamat.gui.widgets.plotting as p
    res["heavy_loaded"] = sorted(
        m for m in sys.modules if m.startswith("dynamat.gui.widgets.plotting.")
    )
    res["backend"] = matplotlib.get_backend()

    # -- no resolution: __dir__ reads __all__, NoSuchThing is not a name ---
    res["dir_ok"] = sorted(p.__all__) == dir(p)
    try:
        p.NoSuchThing
        res["unknown"] = "NO RAISE"
    except AttributeError:
        res["unknown"] = "AttributeError"
    try:
        p.MatplotlibPlotWidgett
        res["typo"] = "NO RAISE"
    except AttributeError:
        res["typo"] = "AttributeError"

    # -- resolves exactly one name ----------------------------------------
    first = p.create_plot_widget
    res["cached"] = bool(first is p.create_plot_widget
                         and "create_plot_widget" in vars(p))
    res["band_imported"] = "dynamat.gui.widgets.plotting.aggregate_band" in sys.modules

    # -- resolves everything: must stay last ------------------------------
    res["missing"] = [n for n in p.__all__ if not hasattr(p, n)]

    print(json.dumps(res))
"""

#: Startup path guard.  Its own interpreter: the point is what
#: ``base_wizard_page`` alone drags in, so it must not follow an import
#: of the plotting package.
_BASE_WIZARD_PROBE = """
    import json, sys
    import dynamat.gui.widgets.base.base_wizard_page  # noqa
    print(json.dumps({
        "plot_widget_imported":
            "dynamat.gui.widgets.plotting.matplotlib_plot_widget" in sys.modules,
    }))
"""

#: Optional-backend contract.  Its own interpreter: it monkeypatches
#: ``importlib.import_module`` process-wide.
_PLOTLY_OPTIONAL_PROBE = """
    import json, importlib
    import dynamat.gui.widgets.plotting as p

    real = importlib.import_module
    def boom(name, package=None):
        if name.endswith("plotly_plot_widget"):
            raise ImportError("simulated missing backend")
        return real(name, package)
    importlib.import_module = boom

    v = p.PlotlyPlotWidget
    print(json.dumps({"resolved": None if v is None else v.__name__}))
"""

#: One pristine interpreter each -- the assertion *is* "this was the
#: first ``dynamat.gui`` import", so these can never be batched.
_SUBPACKAGE_IMPORTS = {
    "dependencies-first": "from dynamat.gui.dependencies import DependencyManager",
    "core-first": "from dynamat.gui.core import WidgetFactory",
    "builders-first": "from dynamat.gui.builders import OntologyFormBuilder",
    "widgets-first": "from dynamat.gui.widgets import QuantityValueWidget",
    "main_window-first": "from dynamat.gui.main_window import MainWindow",
    "rdf_core-first": "from dynamat.gui.parsers.rdf_core import save_graph",
}


def _import_only_probe(import_stmt: str) -> str:
    return f"""
        import json
        {import_stmt}
        print(json.dumps({{"ok": True}}))
    """


# ============================================================================
# Probe runner
# ============================================================================

def _scenarios() -> dict[str, str]:
    """Every probe script this module needs, keyed by scenario name."""
    scenarios: dict[str, str] = {
        "facade": _FACADE_PROBE,
        "plotting": _PLOTTING_PROBE,
        "base_wizard": _BASE_WIZARD_PROBE,
        "plotly_optional": _PLOTLY_OPTIONAL_PROBE,
    }
    for key, stmt in _HEADLESS_IMPORTS.items():
        scenarios[f"headless:{key}"] = _headless_probe(stmt)
    for key, stmt in _SUBPACKAGE_IMPORTS.items():
        scenarios[f"subpackage:{key}"] = _import_only_probe(stmt)
    return scenarios


@pytest.fixture(scope="session")
def probes() -> dict[str, dict]:
    """Run every probe interpreter once, concurrently, and collect results.

    Returns a mapping of scenario name to either the probe's parsed JSON
    record or ``{"__error__": ...}``; :func:`_obs` turns the latter into
    a readable failure at the point of use, so one broken scenario fails
    only the tests that read it rather than erroring the whole module.
    """
    scenarios = _scenarios()

    def _one(item: tuple[str, str]) -> tuple[str, dict]:
        name, code = item
        try:
            proc = _run(code)
        except subprocess.TimeoutExpired:
            return name, {"__error__": f"probe timed out after {_PROBE_TIMEOUT_S}s"}
        if proc.returncode != 0:
            return name, {"__error__": f"exit {proc.returncode}\n{proc.stderr[-2000:]}"}
        try:
            return name, json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return name, {"__error__": f"unparseable stdout:\n{proc.stdout[-2000:]}"}

    with ThreadPoolExecutor(max_workers=_PROBE_CONCURRENCY) as pool:
        return dict(pool.map(_one, scenarios.items()))


def _obs(probes: dict[str, dict], scenario: str) -> dict:
    """Return *scenario*'s record, failing with its stderr if it broke."""
    record = probes[scenario]
    if "__error__" in record:
        pytest.fail(f"probe {scenario!r} failed:\n{record['__error__']}")
    return record


# ============================================================================
# Headless imports
# ============================================================================

class TestHeadlessImportsStayHeadless:
    """The behaviour the notebooks depend on."""

    @pytest.mark.parametrize("key", list(_HEADLESS_IMPORTS))
    def test_backend_is_not_flipped(self, probes, key):
        """No headless import may call matplotlib.use("QtAgg").

        This is the defect that sent notebook figures to detached Qt
        windows: the backend is process-global, so one transitive
        import of the plotting widget silently rebound every later
        ``plt.subplots`` in the session.
        """
        backend = _obs(probes, f"headless:{key}")["backend"]
        assert "qt" not in backend.lower(), f"backend flipped to {backend!r}"

    @pytest.mark.parametrize("key", list(_HEADLESS_IMPORTS))
    def test_plotting_widget_is_not_imported(self, probes, key):
        """The module whose import-time side effect sets QtAgg."""
        assert _obs(probes, f"headless:{key}")["plot_widget_imported"] is False

    @pytest.mark.parametrize("key", list(_HEADLESS_IMPORTS))
    def test_pyqt_is_not_imported(self, probes, key):
        """No headless path may need a GUI toolkit installed at all.

        Stricter than the backend check, and only achievable after
        SHACL validation moved out of ``gui.core.form_validator`` into
        ``ontology.validation``: while ``ontology/__init__`` re-exported
        the validator from the GUI package, importing anything from
        ``dynamat.ontology`` loaded ``gui.core`` and therefore PyQt6.
        """
        assert _obs(probes, f"headless:{key}")["pyqt_imported"] is False

    def test_rdf_core_loads_few_gui_modules(self, probes):
        """Guards the facade against re-eagering by accident.

        Before the lazy facades this was 144 modules; the bound is
        deliberately loose so that ordinary refactors do not trip it,
        while a re-eagered ``__init__`` still would.
        """
        count = _obs(probes, "headless:rdf_core")["gui_modules"]
        assert count < 30, f"{count} dynamat.gui modules loaded for a pure-rdflib helper"


# ============================================================================
# gui / gui.parsers facades
# ============================================================================

class TestFacadeStillResolves:
    """Laziness must not drop a re-export."""

    @pytest.mark.parametrize("module", ["gui", "parsers"])
    def test_every_name_in_all_resolves(self, probes, module):
        missing = _obs(probes, "facade")[f"{module}_missing"]
        assert missing == [], f"unresolvable names in {module}.__all__: {missing}"

    def test_from_import_works(self, probes):
        assert _obs(probes, "facade")["from_import"] == (
            "DynaMatApp OntologyFormBuilder QuantityValueWidget dynamat.gui.core"
        )

    def test_parsers_from_import_works(self, probes):
        assert _obs(probes, "facade")["parsers_from_import"] == (
            "InstanceWriter dynamat.gui.parsers.rdf_core"
        )

    @pytest.mark.parametrize("module", ["gui", "parsers"])
    def test_dir_lists_the_public_api(self, probes, module):
        assert _obs(probes, "facade")[f"{module}_dir_ok"] is True

    @pytest.mark.parametrize("module", ["gui", "parsers"])
    def test_unknown_attribute_raises_attribute_error(self, probes, module):
        assert _obs(probes, "facade")[f"{module}_unknown"] == "AttributeError"

    def test_repeated_access_is_cached(self, probes):
        """``__getattr__`` caches into globals(), so it runs once."""
        assert _obs(probes, "facade")["cached"] is True


# ============================================================================
# widgets.plotting facade
# ============================================================================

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

    @pytest.mark.parametrize("submodule", _HEAVY_PLOTTING_SUBMODULES)
    def test_importing_the_package_loads_no_backend_submodule(self, probes, submodule):
        heavy = _obs(probes, "plotting")["heavy_loaded"]
        assert submodule not in heavy, f"{submodule} imported eagerly by the facade"

    def test_importing_the_package_does_not_flip_the_backend(self, probes):
        """``matplotlib_plot_widget`` calls ``matplotlib.use("QtAgg")``."""
        backend = _obs(probes, "plotting")["backend"]
        assert "qt" not in backend.lower(), f"backend flipped to {backend!r}"

    def test_base_wizard_page_import_stays_plot_free(self, probes):
        """The startup path reaches this module; it must not force a backend.

        ``BaseWizardPage`` is the base class of every wizard page, so a
        module-level ``from ..plotting import create_plot_widget`` here
        put matplotlib on every launch.  The import now lives in
        ``_create_plot``.
        """
        assert _obs(probes, "base_wizard")["plot_widget_imported"] is False

    def test_every_name_in_all_resolves(self, probes):
        missing = _obs(probes, "plotting")["missing"]
        assert missing == [], f"unresolvable names in plotting.__all__: {missing}"

    def test_dir_lists_the_public_api(self, probes):
        assert _obs(probes, "plotting")["dir_ok"] is True

    def test_unknown_attribute_raises_attribute_error(self, probes):
        assert _obs(probes, "plotting")["unknown"] == "AttributeError"

    def test_repeated_access_is_cached(self, probes):
        assert _obs(probes, "plotting")["cached"] is True

    def test_resolving_a_symbol_imports_only_its_own_submodule(self, probes):
        """Asking for the factory must not drag the matplotlib adapter."""
        assert _obs(probes, "plotting")["band_imported"] is False

    def test_plotly_widget_keeps_its_optional_contract(self, probes):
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
        resolved = _obs(probes, "plotly_optional")["resolved"]
        assert resolved is None, f"expected None for a missing backend, got {resolved!r}"

    def test_a_genuinely_missing_symbol_still_raises(self, probes):
        """The optional-``None`` path must not swallow real typos.

        Only names in ``_OPTIONAL`` degrade to ``None``; everything else
        raises, so a mistyped import fails loudly instead of silently
        binding ``None`` and blowing up later at the call site.
        """
        assert _obs(probes, "plotting")["typo"] == "AttributeError"


# ============================================================================
# Import-order independence
# ============================================================================

class TestSubpackagesImportStandalone:
    """Regression guard for the cycles the eager facade used to mask."""

    @pytest.mark.parametrize("key", list(_SUBPACKAGE_IMPORTS))
    def test_import_order_is_free(self, probes, key):
        """Any subpackage may be the first ``dynamat.gui`` import.

        ``dependencies-first`` is the one that actually failed: it walks
        ``widget_values`` -> ``widgets.base`` and back into a
        half-initialised ``dependencies``.
        """
        assert _obs(probes, f"subpackage:{key}")["ok"] is True
