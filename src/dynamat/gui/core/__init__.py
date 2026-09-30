"""
Core building blocks for ontology-driven PyQt6 forms.

Role
----
Top-of-flow for every form the platform renders.  Reads a class URI,
resolves it to :class:`ClassMetadata` via the ontology schema layer,
builds widgets with :class:`WidgetFactory`, lays them out via the
sibling :mod:`dynamat.gui.builders` package, handles value I/O through
:class:`FormDataHandler`, and on save hands the serialised RDF to the
SHACL save gate, :func:`dynamat.gui.parsers.rdf_core.validate_graph`
(``InputContract`` engine).  This package holds the four
components that are concerned only with the form itself — the sibling
``gui.builders`` owns layout composition, ``gui.dependencies`` owns
inter-field reactivity, and ``gui.widgets`` owns the custom widgets.

Ontology Terms
--------------
None referenced by URI.  Consumes :class:`ClassMetadata` /
:class:`PropertyMetadata` from :mod:`dynamat.ontology.schema`; the
ontology vocabulary lives one layer up.  SHACL validation works
against the per-shape TTL files under ``dynamat/ontology/shapes/``,
loaded into :attr:`OntologyManager.graph`.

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
- :mod:`dynamat.gui.core.widget_ledger` — the per-build
  :class:`WidgetBuildReport` / :class:`WidgetBuildRecord` ledger that
  :class:`WidgetFactory` fills and :class:`FormManager` attaches to
  every form as ``build_report``.
- :mod:`dynamat.gui.core.form_contract` — the nine-attribute
  form-widget contract (:data:`FORM_WIDGET_CONTRACT`), its single
  writer :func:`attach_form_contract`, and the
  :func:`validate_form_contract` check both ``build_form`` facades in
  :mod:`dynamat.gui.builders` run on every widget they return.
- :mod:`dynamat.gui.parsers.instance_writer` — downstream consumer;
  validates serialised RDF through
  :func:`dynamat.gui.parsers.rdf_core.validate_graph` before save.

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
              FormDataHandler         FormManager caches     rdf_core.validate_graph
              (extract / populate      (metadata only,         (SHACL save gate,
              / reset values)          reload_count driven)     severity split)

Public API
----------
>>> from dynamat.gui.core import (
...     WidgetFactory, resolve_widget_type,
...     WidgetBuildReport, WidgetBuildRecord, PopulationOutcome,
...     FormManager, FormStyle, FormField,
...     FORM_WIDGET_CONTRACT, FormContractError,
...     attach_form_contract, validate_form_contract,
...     FormDataHandler,
... )

SHACL validation is **not** re-exported here.  It moved to
:mod:`dynamat.ontology.validation`, which is the layer that owns the
shape TTLs; import it from there:

>>> from dynamat.ontology import SHACLValidator, ValidationSeverity
"""

from .widget_factory import WidgetFactory, resolve_widget_type
from .widget_ledger import PopulationOutcome, WidgetBuildRecord, WidgetBuildReport
from .form_field import FormField
from .form_contract import (
    FORM_WIDGET_CONTRACT,
    FormContractError,
    attach_form_contract,
    validate_form_contract,
)
from .form_manager import FormManager, FormStyle
from .data_handler import FormDataHandler

__all__ = [
    # Widget construction
    'WidgetFactory',
    'resolve_widget_type',
    # Per-build widget ledger (WidgetFactory.record_build / last_build)
    'WidgetBuildReport',
    'WidgetBuildRecord',
    'PopulationOutcome',
    # Form orchestration
    'FormManager',
    'FormStyle',
    'FormField',
    # Form-widget contract (writer + validator)
    'FORM_WIDGET_CONTRACT',
    'FormContractError',
    'attach_form_contract',
    'validate_form_contract',
    # Value I/O
    'FormDataHandler',
]
