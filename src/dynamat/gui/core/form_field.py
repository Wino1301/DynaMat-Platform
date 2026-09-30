"""
Value object binding a PyQt6 widget to the ontology property that built it.

Role
----
Single-purpose module hosting the :class:`FormField` dataclass.  A
:class:`FormField` is produced by :class:`LayoutManager` (and by
:meth:`FormManager._create_fallback_form`) for every property-widget
pair rendered into a form, and consumed downstream by every piece of
the form stack that needs to reach the widget, the ontology metadata,
the group, or the sibling label from a single payload:
:class:`FormDataHandler` for extract / populate / reset,
:class:`DependencyManager` for inter-field reactivity and visibility,
the SHACL results (via
:func:`dynamat.gui.parsers.rdf_core.validate_graph`) for error
highlighting, and :mod:`dynamat.gui.parsers.instance_writer` for the
save path.

Ontology Terms
--------------
None referenced by URI.  Carries :class:`PropertyMetadata` and the
property's canonical URI as data.

Related Modules
---------------
- :class:`dynamat.ontology.schema.PropertyMetadata` — the per-property
  payload :class:`FormField` wraps.
- :class:`dynamat.gui.core.form_manager.FormManager` — orchestrates
  :class:`FormField` construction via the layout layer; attaches the
  produced dict onto the form widget as ``form_fields``.
- :class:`dynamat.gui.builders.layout_manager.LayoutManager` — builds
  :class:`FormField` instances alongside each ``QLabel`` +
  ``QWidget`` pair it renders.
- :class:`dynamat.gui.core.data_handler.FormDataHandler` — iterates
  :attr:`form_widget.form_fields` to extract / populate values.
- :class:`dynamat.gui.dependencies.dependency_manager.DependencyManager`
  — reaches through :class:`FormField` to hide / disable fields
  based on ontology-declared rules.

Notes
-----
Extracted from :mod:`dynamat.gui.core.form_manager` during the
gui/builders pass (commit TBD).  The class is re-exported from
:mod:`dynamat.gui.core` so the historical
``from dynamat.gui.core import FormField`` import path continues to
work unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtWidgets import QWidget

from ...ontology import PropertyMetadata


@dataclass
class FormField:
    """
    A form field with its widget and the metadata that built it.

    One :class:`FormField` is produced for every property-widget
    pair rendered into a form; the full collection lives on the
    form widget's ``form_fields`` attribute keyed by property URI.

    Attributes
    ----------
    widget : QWidget
        The PyQt6 widget rendered for this property.
    property_uri : str
        Full URI of the ontology property (prefixed or full form
        depending on whether the source was a prefixed lookup or a
        direct URI string).
    property_metadata : PropertyMetadata
        Parsed ontology payload driving widget construction,
        validation, and unit / quantity-kind lookups.
    group_name : str
        Name of the form group this field belongs to.  Empty string
        on the fallback-form path (which produces a flat layout
        without groups).
    required : bool, optional
        Whether this field is required for form submission.  Mirrors
        ``property_metadata.is_required``.
    label : str, optional
        Display label as rendered in the form.  Produced via the
        shared ``build_field_label_text`` helper and therefore
        includes the ``" *"`` suffix for required fields.
    label_widget : QWidget, optional
        Reference to the ``QLabel`` widget bound into the layout,
        kept so :class:`DependencyManager` can hide the label
        alongside the field widget when visibility rules fire.
    """

    widget: QWidget
    property_uri: str
    property_metadata: PropertyMetadata
    group_name: str
    required: bool = False
    label: str | None = None
    label_widget: QWidget | None = None
