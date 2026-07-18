"""
Abstract base class for rendering form groups from ontology property metadata.

Role
----
Defines :class:`GroupBuilder`, the per-group rendering seam in the
ontology-driven form pipeline: ``CustomizableFormBuilder`` resolves a
builder for each ``gui:hasFormGroup`` name and calls
:meth:`GroupBuilder.build_group` with that group's already-sorted
``PropertyMetadata`` entries. Each builder returns a fully laid-out
group container plus a property-URI to ``FormField`` dict, which the
consumer merges across groups and attaches to the top-level form
widget. Custom subclasses replace the default layout with
group-specific arrangements (intermediate calculations, section
headers) while widget creation stays with the shared ``WidgetFactory``.

Ontology Terms
--------------
- ``gui:hasFormGroup`` — annotation that assigns a property to a named
  form group; the ``group_name`` argument passed to ``build_group`` is
  sourced from this annotation.

Related Modules
---------------
- :mod:`dynamat.ontology` — source of ``PropertyMetadata`` entries.
- :mod:`dynamat.gui.core` — defines ``FormField`` and ``WidgetFactory``.
- :mod:`dynamat.gui.builders.default_group_builder` — concrete subclass
  used as the default when no custom builder is registered.
- :mod:`dynamat.gui.builders.customizable_form_builder` — the consumer
  that iterates ``build_group`` calls, merges the returned field dicts,
  and attaches the result to the top-level form widget.

Notes
-----
Custom builders enable group-specific layouts and intermediate display
widgets (calculations, section headers, derived values) while keeping
the ontology the source of truth for which properties appear in which
group. Builders do **not** own the ``form_fields`` attribute on the
top-level form widget — that is set by the form-building consumer after
merging the per-group dicts; see :meth:`build_group` for the full
ownership contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget

    from ...ontology import PropertyMetadata
    from ..core import FormField
    from ..core.widget_factory import WidgetFactory


class GroupBuilder(ABC):
    """
    Abstract base class for rendering a form group from property metadata.

    Subclasses own the full group container: they create the widgets, lay
    them out, and may inject intermediate display widgets (calculations,
    derived values, section headers) alongside the ontology-driven fields.
    ``create_widgets_for_group`` is a convenience helper subclasses may
    call to obtain a dict of property-URI to widget via the shared
    ``WidgetFactory``.

    Parameters
    ----------
    widget_factory : WidgetFactory
        Factory used to build widgets from ``PropertyMetadata`` entries.

    Attributes
    ----------
    widget_factory : WidgetFactory
        The factory supplied at construction time; retained for use inside
        ``build_group`` and ``create_widgets_for_group``.

    See Also
    --------
    DefaultGroupBuilder : Reference implementation invoked by
        ``CustomizableFormBuilder`` when no custom builder is registered
        for a group.
    """

    def __init__(self, widget_factory: WidgetFactory) -> None:
        self.widget_factory = widget_factory

    @abstractmethod
    def build_group(
        self,
        group_name: str,
        properties: list[PropertyMetadata],
        parent: QWidget | None = None,
    ) -> tuple[QWidget, dict[str, FormField]]:
        """
        Build a complete group widget with fields and any intermediate displays.

        Implementations own the group container only: they construct a
        ``QWidget`` (typically a ``QGroupBox`` or framed container),
        populate it with ontology-driven widgets plus any intermediate
        displays, and return the container together with the per-group
        ``FormField`` dict. The consuming form builder (see
        ``CustomizableFormBuilder.build_form``) adds the returned widget
        to the top-level layout, merges the returned dict into an
        all-groups ``form_fields`` dict, and attaches that merged dict
        onto the top-level form widget. Implementations therefore MUST
        NOT attach ``form_fields`` (or ``groups_created`` /
        ``widgets_added``) to their returned container — those attributes
        live on the top-level form widget, not on any group widget.

        Implementations must:

        1. Create a container widget for the group.
        2. Create widgets for the provided properties using
           ``self.widget_factory``.
        3. Arrange widgets in the desired layout.
        4. Optionally add intermediate display widgets (calculations,
           derived values, section headers).
        5. Return the container widget together with a dict of
           ``FormField`` entries for every ontology-driven field it
           rendered.

        Parameters
        ----------
        group_name : str
            Name of the form group, sourced from the ``gui:hasFormGroup``
            annotation on the underlying properties.
        properties : list of PropertyMetadata
            Properties that belong to this group, already sorted and
            filtered by the caller.
        parent : QWidget or None, optional
            Parent widget for the returned container. Defaults to ``None``.

        Returns
        -------
        tuple of (QWidget, dict of str to FormField)
            The container widget and a mapping of property URI to
            ``FormField`` for every field rendered inside it. The dict
            is merged by the caller; do not attach it to the container.
        """

    def create_widgets_for_group(
        self,
        properties: list[PropertyMetadata],
    ) -> dict[str, QWidget]:
        """
        Create widgets for every property in a group via the shared factory.

        Convenience helper for subclasses. Iterates ``properties`` and
        delegates to ``self.widget_factory.create_widget`` for each entry;
        properties for which the factory returns ``None`` are skipped.

        Parameters
        ----------
        properties : list of PropertyMetadata
            Properties to create widgets for.

        Returns
        -------
        dict of str to QWidget
            Mapping of property URI to created widget, omitting any
            properties the factory declined to build.
        """
        widgets = {}
        for prop in properties:
            widget = self.widget_factory.create_widget(prop)
            if widget is not None:
                widgets[prop.uri] = widget
        return widgets
