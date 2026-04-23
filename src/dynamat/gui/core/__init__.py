"""
Core building blocks for ontology-driven PyQt6 forms.

Role
----
Top-of-flow for every form the platform renders.  Reads a class URI,
resolves it to :class:`ClassMetadata` via the ontology schema layer,
builds widgets with :class:`WidgetFactory`, lays them out via the
sibling :mod:`dynamat.gui.builders` package, handles value I/O through
:class:`FormDataHandler`, and runs SHACL validation with
:class:`SHACLValidator` on save.  This package holds the four
components that are concerned only with the form itself — the sibling
``gui.builders`` owns layout composition, ``gui.dependencies`` owns
inter-field reactivity, and ``gui.widgets`` owns the custom widgets.

Ontology Terms
--------------
None referenced by URI.  Consumes :class:`ClassMetadata` /
:class:`PropertyMetadata` from :mod:`dynamat.ontology.schema`; the
ontology vocabulary lives one layer up.  SHACL validation works
against the per-shape TTL files under ``dynamat/ontology/shapes/``
loaded by :class:`SHACLValidator`.

Related Modules
---------------
- :mod:`dynamat.ontology.manager.OntologyManager` — upstream; supplies
  class metadata and the ``reload_count`` sentinel that drives
  :class:`FormManager` cache invalidation.
- :mod:`dynamat.gui.builders.layout_manager.LayoutManager` — layout
  composition (imported lazily from :class:`FormManager.__init__`
  because ``gui.builders`` depends on ``gui.core``).
- :mod:`dynamat.gui.widgets.base.quantity_value_widget` — custom
  compound widget produced by :class:`WidgetFactory` for measurement
  properties.
- :mod:`dynamat.gui.parsers.instance_writer` — downstream consumer;
  uses :class:`SHACLValidator` to validate serialised RDF before
  save.

Architecture
------------
::

    ClassMetadata  ──►  WidgetFactory  ──►  widgets dict
                                              │
                                              ▼
                                        LayoutManager
                                              │
                                              ▼
                                         form widget
                                              │
                      ┌───────────────────────┼────────────────────────┐
                      ▼                       ▼                        ▼
              FormDataHandler         FormManager caches         SHACLValidator
              (extract / populate      (form + metadata,         (SHACL shapes,
              / reset values)          reload_count driven)       severity split)

Public API
----------
>>> from dynamat.gui.core import (
...     WidgetFactory, resolve_widget_type,
...     FormManager, FormStyle, FormField,
...     FormDataHandler,
...     SHACLValidator, ValidationResult, ValidationIssue,
...     ValidationSeverity,
... )
"""

from .widget_factory import WidgetFactory, resolve_widget_type
from .form_field import FormField
from .form_manager import FormManager, FormStyle
from .data_handler import FormDataHandler
from .form_validator import (
    SHACLValidator,
    ValidationResult,
    ValidationIssue,
    ValidationSeverity,
)

__all__ = [
    # Widget construction
    'WidgetFactory',
    'resolve_widget_type',
    # Form orchestration
    'FormManager',
    'FormStyle',
    'FormField',
    # Value I/O
    'FormDataHandler',
    # SHACL validation
    'SHACLValidator',
    'ValidationResult',
    'ValidationIssue',
    'ValidationSeverity',
]
