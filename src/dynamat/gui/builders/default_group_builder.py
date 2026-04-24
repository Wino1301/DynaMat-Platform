"""
Default group builder — ``QGroupBox`` + ``QFormLayout`` pair per group.

Role
----
Concrete :class:`~dynamat.gui.builders.group_builder.GroupBuilder`
implementation that preserves the pre-refactor form-generation
behaviour: a ``QGroupBox`` titled with the formatted group name,
containing a ``QFormLayout`` of label-widget pairs for each property
in ``display_order``.  Consumed by
:class:`~dynamat.gui.builders.customizable_form_builder.CustomizableFormBuilder`
as the default builder when no custom :class:`GroupBuilder` is
registered for a given group name.

Ontology Terms
--------------
None referenced by URI.  Consumes the
:class:`~dynamat.ontology.schema.PropertyMetadata` fields
``display_name``, ``name``, ``label``, ``is_required``, and
``display_order`` via the shared formatter helpers in
:mod:`.layout_manager`.

Related Modules
---------------
- :class:`.group_builder.GroupBuilder` — abstract base class.
- :mod:`.layout_manager` — source of the shared
  :func:`format_group_name` / :func:`sort_properties_by_display_order` /
  :func:`build_field_label_text` helpers this builder reuses so its
  output matches :class:`LayoutManager` byte-for-byte.
- :class:`.customizable_form_builder.CustomizableFormBuilder` — sole
  consumer today.
"""
from __future__ import annotations

from PyQt6.QtWidgets import QFormLayout, QGroupBox, QLabel, QWidget

from ...ontology import PropertyMetadata
from ..core import FormField
from .group_builder import GroupBuilder
from .layout_manager import (
    build_field_label_text,
    format_group_name,
    sort_properties_by_display_order,
)


class DefaultGroupBuilder(GroupBuilder):
    """
    ``QGroupBox`` + ``QFormLayout`` implementation of :class:`GroupBuilder`.

    Preserves the exact behaviour of the original pre-refactor form
    generation system: a ``QGroupBox`` with the formatted group name
    as its title, containing label-widget rows for each property in
    the group sorted by ``display_order``.  Required fields receive a
    trailing ``" *"`` in the label. The ``__init__`` signature and
    the ``widget_factory`` attribute are inherited unchanged from
    :class:`GroupBuilder`; see that class for the parameter contract.

    See Also
    --------
    GroupBuilder : Abstract base class defining the ``build_group`` /
        ``create_widgets_for_group`` contract and the ``widget_factory``
        attribute.
    dynamat.gui.builders.customizable_form_builder.CustomizableFormBuilder :
        Sole consumer; selects a :class:`GroupBuilder` per group and
        merges the returned ``FormField`` dicts onto the top-level form
        widget.
    dynamat.gui.builders.layout_manager : Provides the
        :func:`format_group_name`, :func:`sort_properties_by_display_order`,
        and :func:`build_field_label_text` helpers reused here so that
        :class:`DefaultGroupBuilder`-built groups and
        :class:`LayoutManager`-built groups render identically.

    Notes
    -----
    - All output-formatting helpers — group-name casing, display
      order, label text — are imported from :mod:`.layout_manager`
      so :class:`DefaultGroupBuilder`-built groups and
      :class:`LayoutManager`-built groups render identically.
    - Exceptions raised during widget creation propagate to the
      caller; :class:`~dynamat.gui.builders.customizable_form_builder.CustomizableFormBuilder`
      owns the top-level error handling for the form.
    """

    def build_group(
        self,
        group_name: str,
        properties: list[PropertyMetadata],
        parent: QWidget | None = None,
    ) -> tuple[QWidget, dict[str, FormField]]:
        """
        Build one ``QGroupBox`` with a ``QFormLayout`` of label-widget rows.

        Notes
        -----
        - The ``QGroupBox`` title is ``format_group_name(group_name)``.
        - Properties are rendered in ``display_order`` via
          :func:`sort_properties_by_display_order`; any property for
          which the widget factory returns ``None`` is silently skipped.
        - Labels are produced by :func:`build_field_label_text`, which
          appends ``" *"`` to required fields.
        - Consistent with the base-class ownership contract, the
          returned ``group_box`` carries no ``form_fields`` /
          ``groups_created`` / ``widgets_added`` attribute — the
          ``FormField`` dict is returned alongside and attached by the
          consumer to the top-level form widget.

        See Also
        --------
        GroupBuilder.build_group : Parameter and return-value contract.
        """
        group_box = QGroupBox(format_group_name(group_name), parent)
        form_layout = QFormLayout(group_box)

        widgets = self.create_widgets_for_group(properties)
        form_fields: dict[str, FormField] = {}

        for prop in sort_properties_by_display_order(properties):
            if prop.uri not in widgets:
                continue
            widget = widgets[prop.uri]
            label_text = build_field_label_text(prop)
            label = QLabel(label_text)

            form_layout.addRow(label, widget)
            form_fields[prop.uri] = FormField(
                widget=widget,
                property_uri=prop.uri,
                property_metadata=prop,
                group_name=group_name,
                required=prop.is_required,
                label=label_text,
                label_widget=label,
            )

        return group_box, form_fields
