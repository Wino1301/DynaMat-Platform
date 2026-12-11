"""
DynaMat desktop application — public entry points and re-exports.

Role
----
Aggregates the GUI's top-level surface so callers can write
``from dynamat.gui import DynaMatApp, OntologyFormBuilder, ...`` without
reaching into subpackages. The package is split into four cooperating
subpackages (``core``, ``builders``, ``dependencies``, ``widgets``)
that drive the ontology-to-form pipeline; ``app.py`` and
``main_window.py`` host the chrome that wires them together.

Every re-export is materialised **lazily** through :pep:`562`
``__getattr__``.  Importing this package costs nothing on its own —
PyQt6 and the plotting widgets load on first attribute access, not at
import time.  That matters because Python executes a package's
``__init__`` before any of its submodules: an eager facade here meant
``from dynamat.gui.parsers.rdf_core import create_quantity_value`` — a
pure-rdflib helper with no Qt anywhere in its own import graph — pulled
in the entire desktop application, ~3 s and 140+ modules, and flipped
matplotlib's backend to ``QtAgg`` as a side effect of
:mod:`dynamat.gui.widgets.plotting.matplotlib_plot_widget`.  Headless
consumers (:mod:`dynamat.models.calibration.io.ttl_writer`,
:mod:`dynamat.mechanical.shpb.io.results_graph_builder`,
:mod:`dynamat.ontology.query.reference_check`) and the JC-PINN
notebooks paid that cost for a facade they never touch.  Mirrors the
lazy pattern in :mod:`dynamat.models.calibration.pinn`.

Related Modules
---------------
- :mod:`dynamat.gui.core` — widget factory, form manager, data handler,
  SHACL validator
- :mod:`dynamat.gui.builders` — form-building orchestration and layout
  strategies
- :mod:`dynamat.gui.dependencies` — TTL-driven constraint engine,
  calculation engine, generation engine
- :mod:`dynamat.gui.widgets` — base primitives, plotting, forms,
  analysis-pathway wizards
- :mod:`dynamat.gui.parsers` — RDF writers; Qt-free, and the main
  reason this facade is lazy

Notes
-----
``__getattr__`` runs :func:`_bootstrap` before resolving anything, so
the subpackages always load in the one order known to work (see
``_EAGER_ORDER``).  Accessing any single symbol therefore materialises
the whole GUI, exactly as the previous eager facade did — the win is
that non-GUI importers never trigger it at all.

The one thing importing the package does do is
:func:`dynamat._windows_icu.prefer_system_icu`: in a conda environment on
Windows it loads Windows' ICU so that PyQt6, imported by any submodule
later, does not pick up conda's copy.  Elsewhere it is a no-op.
"""

from __future__ import annotations

import importlib
from typing import Any

from dynamat._windows_icu import prefer_system_icu

# Before any PyQt6 import below this package: in a conda env on Windows,
# Qt would otherwise load conda's ICU and fail to import.
prefer_system_icu()

# Order matters: .app -> .main_window pulls in the widgets package
# (via .widgets.analysis.shpb) before .dependencies tries to import
# QuantityValueWidget from a half-loaded widgets package. Keep this
# ordering when adding new top-level imports.
_EAGER_ORDER = (
    ".app",
    ".main_window",
    ".builders",
    ".core",
    ".dependencies",
    ".widgets",
)

#: Re-exported symbol -> the submodule that defines it.
_SYMBOL_MODULES = {
    # Application chrome
    "DynaMatApp": ".app",
    "MainWindow": ".main_window",

    # Form-building façade
    "OntologyFormBuilder": ".builders",
    "LayoutManager": ".builders",

    # Core form primitives
    "WidgetFactory": ".core",
    "FormManager": ".core",
    "FormField": ".core",
    "FormDataHandler": ".core",

    # Dependency / calculation engines
    "DependencyManager": ".dependencies",
    "CalculationEngine": ".dependencies",

    # Widgets
    "SpecimenFormWidget": ".widgets",
    "QuantityValueWidget": ".widgets",
}

#: Subpackages re-exported as attributes of this package.
_SUBMODULES = frozenset({"core", "builders", "dependencies", "widgets"})

_bootstrapped = False


def _bootstrap() -> None:
    """Import the GUI subpackages once, in the order that works.

    Idempotent.  The guard is set before the loop so that a submodule
    importing back through this facade cannot recurse — no submodule
    does today, and this keeps that from becoming a stack overflow if
    one ever starts.
    """
    global _bootstrapped
    if _bootstrapped:
        return
    _bootstrapped = True
    for module in _EAGER_ORDER:
        importlib.import_module(module, __name__)


def __getattr__(name: str) -> Any:
    """Materialise a re-exported symbol or subpackage on first access."""
    if name in _SYMBOL_MODULES:
        _bootstrap()
        value = getattr(importlib.import_module(_SYMBOL_MODULES[name], __name__), name)
        globals()[name] = value          # cache: __getattr__ runs once per name
        return value
    if name in _SUBMODULES:
        _bootstrap()
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    # Application chrome
    'DynaMatApp',
    'MainWindow',

    # Form-building façade
    'OntologyFormBuilder',
    'LayoutManager',

    # Core form primitives
    'WidgetFactory',
    'FormManager',
    'FormField',
    'FormDataHandler',

    # Dependency / calculation engines
    'DependencyManager',
    'CalculationEngine',

    # Widgets
    'SpecimenFormWidget',
    'QuantityValueWidget',

    # Submodules
    'core',
    'builders',
    'dependencies',
    'widgets',
]

__version__ = "1.0.0"
