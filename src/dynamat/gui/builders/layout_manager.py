"""
Layout composition for ontology-driven PyQt6 forms.

Role
----
Turns a ``{group_name: [PropertyMetadata, ...]}`` mapping plus a
``{property_uri: QWidget}`` mapping into a fully laid-out form
widget.  Four layout strategies are supported — grouped ``QGroupBox``
(default), tabbed ``QTabWidget``, two-column, and a "single group
called Properties" fallback — each wrapped in a scrollable
container.  Called by
:class:`dynamat.gui.core.form_manager.FormManager` after widget
construction; the sibling ``OntologyFormBuilder`` /
``CustomizableFormBuilder`` facades consume this layer transitively.

Also hosts the package-internal formatting / ordering helpers
(:func:`format_group_name`, :func:`format_property_name`,
:func:`sort_properties_by_display_order`, :func:`get_group_display_order`,
:func:`build_field_label_text`, :func:`make_error_label`) shared with
the :mod:`.default_group_builder` and :mod:`.customizable_form_builder`
siblings.

Ontology Terms
--------------
None referenced by URI.  Consumes the
:class:`~dynamat.ontology.schema.PropertyMetadata` fields ``uri``,
``name``, ``display_name``, ``label``, ``display_order``,
``group_order``, and ``is_required`` to drive label text, field
order, group order, and required-field styling.

Related Modules
---------------
- :class:`dynamat.ontology.schema.PropertyMetadata` — dataclass read
  by every formatter and sort helper here.
- :class:`dynamat.gui.core.form_manager.FormManager` — primary caller;
  dispatches to the four ``create_*_form`` entry points based on
  :class:`~dynamat.gui.core.form_manager.FormStyle`.
- :class:`dynamat.gui.core.widget_factory.FormField` — dataclass
  bound into each rendered label-widget pair.
- :mod:`dynamat.gui.builders.default_group_builder` — reuses the
  module-level formatter helpers to match this module's output.
- :mod:`dynamat.gui.builders.customizable_form_builder` — reuses
  :func:`get_group_display_order` and :func:`format_group_name`.

Notes
-----
- :class:`LayoutStyle` is kept for backward compatibility but is not
  the enum :class:`FormManager` dispatches against — that is
  :class:`~dynamat.gui.core.form_manager.FormStyle`.  Dual-enum
  consolidation is tracked separately; consumers today treat
  :class:`LayoutStyle` as a tracking tag.
- Every entry point — including :func:`make_error_label` — attaches
  the same three attributes to its returned widget:
  ``form_fields`` (``dict[str, FormField]``), ``groups_created``
  (``int``), and ``widgets_added`` (``int``).  Callers never need
  to guard with ``hasattr``.
- ``groups_created`` reflects the count of *non-empty* groups
  actually rendered, not the raw count declared in
  :class:`ClassMetadata`.  :class:`~dynamat.gui.core.form_manager.FormManager`
  flows this value through unchanged (resolved 2026-04-23 in
  commit ``4a6da26``).
- Error handling is centralised at the outermost
  :meth:`LayoutManager.create_grouped_form` catch and at the
  per-group inner try inside the same method; inner helpers
  propagate up to those two handlers.
"""
from __future__ import annotations

import logging
import re
from enum import Enum

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...ontology import PropertyMetadata
from ..core import FormField

logger = logging.getLogger(__name__)


# ───────────────── Module-level constants ─────────────────

_GROUP_BOX_STYLESHEET = """
QGroupBox {
    font-weight: bold;
    border: 2px solid gray;
    border-radius: 5px;
    margin-top: 1ex;
    padding-top: 10px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px 0 5px;
}
"""

_REQUIRED_FIELD_STYLESHEET = "border-left: 3px solid orange;"

_ERROR_LABEL_STYLESHEET = "color: red; padding: 20px;"

# Properties / groups without an ontology-declared order sort to the
# end.  Kept high enough that numeric orders never collide.
_DEFAULT_DISPLAY_ORDER = 999
_DEFAULT_GROUP_ORDER = 999

# Precompiled camelCase splitter: inserts a space between a lowercase
# → uppercase transition so "hasOriginalLength" → "has Original Length".
_CAMEL_SPLIT_RE = re.compile(r"([a-z])([A-Z])")


# ───────────────── Shared formatter helpers ─────────────────

def format_group_name(group_name: str) -> str:
    """
    Format a raw group name for display in a ``QGroupBox`` title.

    Splits camelCase at case transitions, replaces underscores and
    hyphens with spaces, and title-cases the result.  Empty names
    fall back to ``"General"``.

    Parameters
    ----------
    group_name : str
        Raw group name from ``gui:hasFormGroup`` or a caller.

    Returns
    -------
    str
        Title-cased display name.
    """
    if not group_name:
        return "General"
    spaced = _CAMEL_SPLIT_RE.sub(r"\1 \2", group_name)
    spaced = spaced.replace("_", " ").replace("-", " ")
    return spaced.title()


def format_property_name(name: str) -> str:
    """
    Format a raw property local name for display as a field label.

    Strips a leading ``has`` prefix when present, then splits
    camelCase — ``"hasOriginalLength"`` becomes ``"Original Length"``.

    Parameters
    ----------
    name : str
        Raw property local name.

    Returns
    -------
    str
        Title-cased display name; ``"Unknown"`` if *name* is empty.
    """
    if not name:
        return "Unknown"
    if name.startswith("has") and len(name) > 3:
        name = name[3:]
    spaced = _CAMEL_SPLIT_RE.sub(r"\1 \2", name)
    return spaced.title()


def sort_properties_by_display_order(
    properties: list[PropertyMetadata],
) -> list[PropertyMetadata]:
    """
    Sort properties by their ``display_order`` annotation, ascending.

    Properties without a set order sort to the end
    (:data:`_DEFAULT_DISPLAY_ORDER`).

    Parameters
    ----------
    properties : list of PropertyMetadata
        Properties to order.

    Returns
    -------
    list of PropertyMetadata
        A new list, stably sorted.
    """
    return sorted(
        properties,
        key=lambda p: (
            p.display_order if p.display_order is not None else _DEFAULT_DISPLAY_ORDER
        ),
    )


def get_group_display_order(
    form_groups: dict[str, list[PropertyMetadata]],
) -> list[str]:
    """
    Return group names ordered for display.

    A group's position is driven by the minimum ``group_order``
    across its properties — so moving a single high-priority property
    into a group pulls the whole group forward.  Empty groups sort
    to the end (:data:`_DEFAULT_GROUP_ORDER`); ties break
    alphabetically.

    Parameters
    ----------
    form_groups : dict
        Mapping of group name → list of properties.

    Returns
    -------
    list of str
        Group names in display order.
    """
    def order(group_name: str) -> int:
        props = form_groups.get(group_name, [])
        if not props:
            return _DEFAULT_GROUP_ORDER
        return min(p.group_order for p in props)

    return sorted(form_groups.keys(), key=lambda g: (order(g), g.lower()))


def build_field_label_text(prop: PropertyMetadata) -> str:
    """
    Build the display label for a property, with required-field asterisk.

    Prefers ``display_name``, falls back to the formatted local name
    (:func:`format_property_name`).  Appends ``" *"`` when
    ``is_required`` is set.

    Parameters
    ----------
    prop : PropertyMetadata

    Returns
    -------
    str

    Notes
    -----
    The fallback to ``format_property_name(prop.name)`` is only reached
    when ``display_name`` is empty — :meth:`PropertyMetadata.__post_init__`
    back-fills ``display_name`` from ``name`` so in practice the
    fallback never fires through the normal construction path. Kept as
    a defensive belt-and-suspenders for callers that construct
    PropertyMetadata via ``object.__new__`` or otherwise bypass
    ``__post_init__``.

    The earlier ``prop.label or`` step was dropped — PropertyMetadata
    has no ``label`` attribute (only ClassMetadata does), so
    ``prop.label`` raised ``AttributeError`` on every invocation that
    reached it. Unreachable in practice thanks to the post-init
    back-fill, but a latent bug regardless.
    """
    label = prop.display_name or format_property_name(prop.name)
    if prop.is_required:
        label += " *"
    return label


def make_error_label(message: str) -> QLabel:
    """
    Return a styled red ``QLabel`` used as a layout fallback.

    The returned widget carries the same attribute shape every
    happy-path LayoutManager entry point attaches — ``form_fields``
    (empty), ``groups_created = 0``, ``widgets_added = 0`` — so
    downstream code can probe any of the three without ``hasattr``
    guards.

    Parameters
    ----------
    message : str
        Human-readable error text.

    Returns
    -------
    QLabel
    """
    label = QLabel(message)
    label.setStyleSheet(_ERROR_LABEL_STYLESHEET)
    label.form_fields = {}
    label.groups_created = 0
    label.widgets_added = 0
    return label


# ───────────────── LayoutStyle enum ─────────────────

class LayoutStyle(Enum):
    """
    Legacy layout-style enum kept for backward compatibility.

    Attributes
    ----------
    GROUPED_FORM : str
        Groups rendered inside ``QGroupBox`` — the default.
    TABBED_FORM : str
        Each group becomes a tab in a ``QTabWidget``.
    SINGLE_COLUMN : str
        Single-column layout without grouping.
    TWO_COLUMN : str
        Two columns with groups split between them.
    GRID_LAYOUT : str
        Grid-based layout for compact display (reserved; not implemented).

    Notes
    -----
    Run-time dispatch inside :class:`~dynamat.gui.core.form_manager.FormManager`
    keys against :class:`~dynamat.gui.core.form_manager.FormStyle`, not
    this enum.  Any ``LayoutStyle`` value a caller passes to
    :class:`~dynamat.gui.builders.ontology_form_builder.OntologyFormBuilder`
    is treated as a tracking tag only; a consolidation pass on the
    dual-enum is tracked separately.
    """

    GROUPED_FORM = "grouped_form"
    TABBED_FORM = "tabbed_form"
    SINGLE_COLUMN = "single_column"
    TWO_COLUMN = "two_column"
    GRID_LAYOUT = "grid_layout"


# ───────────────── LayoutManager class ─────────────────

class LayoutManager:
    """
    Compose pre-built widgets into a scrollable grouped / tabbed / column form.

    Stateless.  Every entry point returns a ``QWidget`` with
    ``form_fields``, ``groups_created``, and ``widgets_added``
    attributes attached — including the error-fallback label — so
    consumers can introspect the result without re-walking the
    widget tree or guarding with ``hasattr``.

    Notes
    -----
    - ``QGroupBox`` and required-field styling is applied from the
      module-level :data:`_GROUP_BOX_STYLESHEET` and
      :data:`_REQUIRED_FIELD_STYLESHEET` constants.  No per-instance
      override is supported; callers wanting a different look
      should subclass and override :meth:`_create_group_widget`.
    - Error handling is centralised.  The outermost
      :meth:`create_grouped_form` wraps composition in a ``try`` /
      ``except`` and returns an error label on catastrophic failure.
      The per-group loop inside that method catches and skips a
      single bad group so the remaining groups still render.  Inner
      helpers — notably :meth:`_create_group_widget` — propagate
      exceptions up to those two handlers rather than swallowing
      them locally.
    """

    # ─── Main entry points ─────────────────────────────────

    def create_grouped_form(
        self,
        form_groups: dict[str, list[PropertyMetadata]],
        widgets: dict[str, QWidget],
        parent: QWidget | None = None,
    ) -> QWidget:
        """
        Compose a scrollable form with one ``QGroupBox`` per non-empty group.

        Parameters
        ----------
        form_groups : dict
            Mapping of group name → ordered list of ``PropertyMetadata``.
        widgets : dict
            Mapping of property URI → pre-constructed widget.
        parent : QWidget, optional
            Qt parent for the outer form widget.

        Returns
        -------
        QWidget
            Form widget with ``form_fields`` / ``groups_created`` /
            ``widgets_added`` attributes attached.  A styled error
            label (also carrying ``form_fields = {}``) is returned
            when top-level composition fails.
        """
        try:
            logger.info(f"Creating grouped form with {len(form_groups)} groups")

            form_widget = QWidget(parent)
            main_layout = QVBoxLayout(form_widget)
            main_layout.setContentsMargins(0, 0, 0, 0)
            main_layout.setSpacing(10)

            scroll_area = QScrollArea()
            scroll_area.setWidgetResizable(True)
            scroll_area.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAsNeeded
            )
            scroll_area.setVerticalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAsNeeded
            )

            content_widget = QWidget()
            content_layout = QVBoxLayout(content_widget)
            content_layout.setSpacing(15)

            form_fields: dict[str, FormField] = {}
            groups_created = 0

            for group_name in get_group_display_order(form_groups):
                properties = form_groups[group_name]
                if not properties:
                    continue
                try:
                    group_widget, group_fields = self._create_group_widget(
                        group_name, properties, widgets,
                    )
                except Exception as exc:
                    logger.error(
                        f"Error creating group '{group_name}': {exc}",
                        exc_info=True,
                    )
                    continue
                if group_widget is None:
                    continue

                content_layout.addWidget(group_widget)
                form_fields.update(group_fields)
                groups_created += 1
                logger.info(
                    f"Successfully created group '{group_name}' with "
                    f"{len(group_fields)} fields"
                )

            content_layout.addStretch()
            scroll_area.setWidget(content_widget)
            main_layout.addWidget(scroll_area)

            form_widget.form_fields = form_fields
            form_widget.groups_created = groups_created
            form_widget.widgets_added = len(form_fields)

            logger.info(
                f"Created form with {groups_created} groups, "
                f"{len(form_fields)} fields"
            )
            return form_widget

        except Exception as exc:
            logger.error(f"Failed to create grouped form: {exc}", exc_info=True)
            return make_error_label(f"Layout Error: {exc}")

    def create_simple_form(
        self,
        properties: list[PropertyMetadata],
        widgets: dict[str, QWidget],
        parent: QWidget | None = None,
    ) -> QWidget:
        """
        Compose every property into a single ``"Properties"`` group.

        Parameters
        ----------
        properties : list of PropertyMetadata
        widgets : dict
        parent : QWidget, optional

        Returns
        -------
        QWidget
            Same shape as :meth:`create_grouped_form`.
        """
        return self.create_grouped_form({"Properties": properties}, widgets, parent)

    def create_two_column_form(
        self,
        form_groups: dict[str, list[PropertyMetadata]],
        widgets: dict[str, QWidget],
        parent: QWidget | None = None,
    ) -> QWidget:
        """
        Split the groups across two columns of independently-built forms.

        Falls back to :meth:`create_grouped_form` when column
        composition fails.

        Parameters
        ----------
        form_groups : dict
        widgets : dict
        parent : QWidget, optional

        Returns
        -------
        QWidget
        """
        try:
            form_widget = QWidget(parent)
            main_layout = QHBoxLayout(form_widget)
            main_layout.setSpacing(20)

            groups_list = list(form_groups.items())
            mid_point = len(groups_list) // 2
            left_groups = dict(groups_list[:mid_point])
            right_groups = dict(groups_list[mid_point:])

            form_fields: dict[str, FormField] = {}
            groups_created = 0
            if left_groups:
                left_form = self.create_grouped_form(left_groups, widgets)
                main_layout.addWidget(left_form, 1)
                form_fields.update(left_form.form_fields)
                groups_created += left_form.groups_created
            if right_groups:
                right_form = self.create_grouped_form(right_groups, widgets)
                main_layout.addWidget(right_form, 1)
                form_fields.update(right_form.form_fields)
                groups_created += right_form.groups_created

            form_widget.form_fields = form_fields
            form_widget.groups_created = groups_created
            form_widget.widgets_added = len(form_fields)
            return form_widget

        except Exception as exc:
            logger.error(f"Error creating two-column form: {exc}", exc_info=True)
            return self.create_grouped_form(form_groups, widgets, parent)

    def create_tabbed_form(
        self,
        form_groups: dict[str, list[PropertyMetadata]],
        widgets: dict[str, QWidget],
        parent: QWidget | None = None,
    ) -> QWidget:
        """
        Compose one ``QTabWidget`` tab per non-empty group.

        Falls back to :meth:`create_grouped_form` when composition
        fails.

        Parameters
        ----------
        form_groups : dict
        widgets : dict
        parent : QWidget, optional

        Returns
        -------
        QWidget
        """
        try:
            tab_widget = QTabWidget(parent)
            form_fields: dict[str, FormField] = {}
            groups_created = 0

            for group_name, properties in form_groups.items():
                if not properties:
                    continue
                tab_form = self.create_grouped_form({group_name: properties}, widgets)
                tab_widget.addTab(tab_form, format_group_name(group_name))
                form_fields.update(tab_form.form_fields)
                groups_created += tab_form.groups_created

            tab_widget.form_fields = form_fields
            tab_widget.groups_created = groups_created
            tab_widget.widgets_added = len(form_fields)
            return tab_widget

        except Exception as exc:
            logger.error(f"Error creating tabbed form: {exc}", exc_info=True)
            return self.create_grouped_form(form_groups, widgets, parent)

    # ─── Private helpers ────────────────────────────────────

    def _create_group_widget(
        self,
        group_name: str,
        properties: list[PropertyMetadata],
        widgets: dict[str, QWidget],
    ) -> tuple[QWidget | None, dict[str, FormField]]:
        """
        Build one ``QGroupBox`` with a ``QFormLayout`` of its property widgets.

        Returns ``(None, {})`` when no properties had matching
        widgets to add.  Exceptions propagate to the outer
        :meth:`create_grouped_form` handler.

        Parameters
        ----------
        group_name : str
        properties : list of PropertyMetadata
        widgets : dict

        Returns
        -------
        tuple
            ``(group_box, form_fields)`` — ``group_box`` is a
            ``QGroupBox`` or ``None``, ``form_fields`` is keyed by
            property URI.
        """
        group_box = QGroupBox(format_group_name(group_name))
        group_box.setStyleSheet(_GROUP_BOX_STYLESHEET)

        form_layout = QFormLayout(group_box)
        form_layout.setLabelAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        form_layout.setFormAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        form_layout.setSpacing(8)

        form_fields: dict[str, FormField] = {}
        for prop in sort_properties_by_display_order(properties):
            if prop.uri not in widgets:
                logger.warning(f"No widget available for property: {prop.uri}")
                continue
            widget = widgets[prop.uri]
            label_text = build_field_label_text(prop)
            label = QLabel(label_text)

            if prop.is_required:
                widget.setStyleSheet(widget.styleSheet() + _REQUIRED_FIELD_STYLESHEET)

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

        if not form_fields:
            logger.warning(f"No fields added to group: {group_name}")
            return None, {}

        logger.debug(f"Created group '{group_name}' with {len(form_fields)} fields")
        return group_box, form_fields


__all__ = ["LayoutManager", "LayoutStyle"]
