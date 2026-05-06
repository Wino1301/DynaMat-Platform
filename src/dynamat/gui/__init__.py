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
"""

# Order matters: .app -> .main_window pulls in the widgets package
# (via .widgets.analysis.shpb) before .dependencies tries to import
# QuantityValueWidget from a half-loaded widgets package. Keep this
# ordering when adding new top-level imports.
from .app import DynaMatApp
from .main_window import MainWindow
from .builders import LayoutManager, LayoutStyle, OntologyFormBuilder
from .core import FormDataHandler, FormField, FormManager, WidgetFactory
from .dependencies import CalculationEngine, DependencyManager
from .widgets import (
    ActionPanelWidget,
    QuantityValueWidget,
    SpecimenFormWidget,
    TerminalWidget,
)

from . import builders, core, dependencies, widgets

__all__ = [
    # Application chrome
    'DynaMatApp',
    'MainWindow',

    # Form-building façade
    'OntologyFormBuilder',
    'LayoutManager',
    'LayoutStyle',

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
    'TerminalWidget',
    'ActionPanelWidget',

    # Submodules
    'core',
    'builders',
    'dependencies',
    'widgets',
]

__version__ = "1.0.0"