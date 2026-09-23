"""
Form-building orchestration for ontology-driven PyQt6 forms.

Role
----
Composes the layout, group, and facade layers that sit on top of
:mod:`dynamat.gui.core`.  A consumer holds a single
:class:`OntologyFormBuilder` (or :class:`CustomizableFormBuilder` when
per-group rendering needs to be overridden), calls
``build_form(class_uri)``, and receives a fully populated form widget
carrying the nine-attribute form-widget contract
(:data:`~dynamat.gui.core.form_contract.FORM_WIDGET_CONTRACT`:
``form_fields`` / ``class_uri`` / ``class_metadata`` / ``form_style``
/ ``widgets_created`` / ``widgets_added`` / ``groups_created`` /
``build_report`` / ``creation_timestamp``).  Both ``build_form``
facades run
:func:`~dynamat.gui.core.form_contract.validate_form_contract` on
every widget they return, error forms included, and raise
:class:`~dynamat.gui.core.form_contract.FormContractError` on a miss.
This package owns layout composition only; widget
construction, value I/O, and SHACL validation live in the sibling
:mod:`dynamat.gui.core`, and inter-field reactivity lives in
:mod:`dynamat.gui.dependencies`.

Ontology Terms
--------------
None referenced by URI.  Consumes the
:class:`~dynamat.ontology.schema.PropertyMetadata` fields ``uri``,
``display_name`` / ``label``, ``display_order``, ``group_order``, and
``is_required`` to drive label text, field order, group order, and
required-field marking.  Group dispatch in
:class:`CustomizableFormBuilder` keys off the ``gui:hasFormGroup``
annotation surfaced by the ontology schema layer.

Related Modules
---------------
- :mod:`dynamat.ontology` — supplies :class:`ClassMetadata` and
  :class:`PropertyMetadata`.
- :mod:`dynamat.gui.core.form_manager.FormManager` — widget creation
  layer; :class:`OntologyFormBuilder` and :class:`LayoutManager` both
  delegate to it.
- :mod:`dynamat.gui.dependencies.dependency_manager` — optional
  constraint-based reactivity, lazy-imported by
  :class:`OntologyFormBuilder` to avoid a ``builders`` ↔
  ``dependencies`` cycle.
- :mod:`dynamat.gui.widgets.shpb` — primary downstream consumer of
  :class:`CustomizableFormBuilder` (one nested ``GroupBuilder`` per
  page that needs an intermediate display).

Architecture
------------
::

    OntologyFormBuilder ───────┐
            │                  │ inherits
            ▼                  │
       FormManager      CustomizableFormBuilder
            │                  │
            │                  ├──► registered GroupBuilder
            ▼                  │      (per gui:hasFormGroup name)
       LayoutManager           │
            │                  └──► DefaultGroupBuilder (fallback)
            ▼
        form widget

Public API
----------
>>> from dynamat.gui.builders import (
...     OntologyFormBuilder,
...     CustomizableFormBuilder,
...     LayoutManager,
...     GroupBuilder, DefaultGroupBuilder,
... )

Notes
-----
- :class:`CustomizableFormBuilder` inherits from
  :class:`OntologyFormBuilder`; consumers that only need standard
  rendering should keep using the parent.  The subclass exists solely
  to dispatch per-group rendering through registered
  :class:`GroupBuilder` instances.
- The six module-level helpers in :mod:`.layout_manager`
  (``format_group_name``, ``format_property_name``,
  ``sort_properties_by_display_order``, ``get_group_display_order``,
  ``build_field_label_text``, ``make_error_label``) are intentionally
  not part of ``__all__`` — they are package-internal sharing surface
  for :mod:`.default_group_builder` and :mod:`.customizable_form_builder`,
  not a stable public API.  ``get_group_display_order`` delegates to
  :func:`dynamat.ontology.schema.metadata.order_form_groups`, which
  owns the group-ordering rule.
"""

from .ontology_form_builder import OntologyFormBuilder
from .layout_manager import LayoutManager
from .group_builder import GroupBuilder
from .default_group_builder import DefaultGroupBuilder
from .customizable_form_builder import CustomizableFormBuilder

__all__ = [
    # Facades
    'OntologyFormBuilder',
    'CustomizableFormBuilder',
    # Layout composition
    'LayoutManager',
    # Per-group rendering
    'GroupBuilder',
    'DefaultGroupBuilder',
]
