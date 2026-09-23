"""
Form-widget attribute contract: the attribute names, the writer, the validator.

Role
----
Every form widget the platform hands to a consumer carries nine plain
Python attributes (``form_fields``, ``class_uri``, ...) that downstream
code reads without ``hasattr`` guards.  The attributes stay flat on the
widget; this module owns their single definition:
:data:`FORM_WIDGET_CONTRACT` names them, :func:`attach_form_contract`
is the one writer every form-producing path routes through, and
:func:`validate_form_contract` is the check the two
``build_form`` facades run on every widget they return.

Ontology Terms
--------------
None referenced by URI.  ``class_metadata`` holds the
:class:`~dynamat.ontology.ClassMetadata` built upstream from the
``gui:`` form annotations; this module only stores it.

Related Modules
---------------
- :mod:`dynamat.gui.core.form_manager` — writes the contract on every
  widget :meth:`FormManager.create_form` returns (success, layout
  fallback, error widget).
- :mod:`dynamat.gui.builders.ontology_form_builder` — writes it on the
  error form and validates every ``build_form`` result.
- :mod:`dynamat.gui.builders.customizable_form_builder` — writes it on
  the per-group form and validates every ``build_form`` result.
- :mod:`dynamat.gui.builders.layout_manager` — sets the three
  layout-owned attributes (``form_fields``, ``groups_created``,
  ``widgets_added``) that the writer's callers pass through.
- :mod:`dynamat.gui.core.widget_ledger` — defines the
  :class:`WidgetBuildReport` stored as ``build_report``.

Notes
-----
The module has no runtime imports from the rest of the package (the
type hints are ``TYPE_CHECKING``-only), so any module in ``gui.core``
or ``gui.builders`` can import it without an ordering constraint.  In
particular :mod:`~dynamat.gui.core.form_manager` imports
:mod:`~dynamat.gui.core.data_handler`, so a contract defined inside
``form_manager`` could never be imported back by ``data_handler``.
"""
from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget

    from ...ontology import ClassMetadata
    from .form_field import FormField
    from .form_manager import FormStyle
    from .widget_ledger import WidgetBuildReport


# Attributes every form widget returned to a consumer carries, in the
# order attach_form_contract writes them and validate_form_contract
# reports them.
FORM_WIDGET_CONTRACT: tuple[str, ...] = (
    "form_fields",
    "class_uri",
    "class_metadata",
    "form_style",
    "widgets_created",
    "widgets_added",
    "groups_created",
    "build_report",
    "creation_timestamp",
)


class FormContractError(AttributeError):
    """
    A form widget is missing one or more :data:`FORM_WIDGET_CONTRACT` attributes.

    Raised by :func:`validate_form_contract`.  Subclasses
    :class:`AttributeError` because the failure is exactly the
    ``AttributeError`` a consumer would otherwise hit later, at the
    first unguarded ``form.<attr>`` read; raising it at the facade
    names every missing attribute and the build path that dropped
    them.  It signals a programming error in a form-producing path,
    not a user or ontology error, so callers should not catch it.
    """


def attach_form_contract(
    widget: QWidget,
    *,
    class_uri: str | None,
    class_metadata: ClassMetadata | None,
    form_style: FormStyle | None,
    widgets_created: int,
    form_fields: dict[str, FormField],
    groups_created: int,
    widgets_added: int,
    build_report: WidgetBuildReport | None,
) -> None:
    """
    Set every :data:`FORM_WIDGET_CONTRACT` attribute on *widget*.

    The only writer of the contract: :meth:`FormManager.create_form`
    (success, layout fallback, error widget),
    :meth:`CustomizableFormBuilder.build_form` and
    :meth:`OntologyFormBuilder._create_error_form` all route through
    it.  Every argument is keyword-only and required, so a new path
    cannot leave an attribute out.  ``creation_timestamp`` is set here
    to ``datetime.now()``.

    Parameters
    ----------
    widget : QWidget
        The form widget returned to the consumer.
    class_uri : str or None
        Ontology class URI the form was built for (prefixed or full
        form).  ``None`` on :class:`FormManager`'s error widget; the
        builders' error form keeps the URI the caller passed.
    class_metadata : ClassMetadata or None
        Metadata the form was built from.  ``None`` on error forms.
    form_style : FormStyle or None
        Layout style :class:`FormManager` dispatched on.  ``None`` on
        error forms and on :class:`CustomizableFormBuilder` forms,
        whose per-group dispatch is not :class:`FormStyle`-driven.
    widgets_created : int
        Widgets the :class:`WidgetFactory` produced for this build.
        ``0`` on error forms.
    form_fields : dict[str, FormField]
        Property-URI -> :class:`FormField` for every field in the form.
        Empty on error forms.
    groups_created : int
        Non-empty groups rendered (the layout's count, not
        ``len(class_metadata.form_groups)``).  ``0`` on error forms and
        on the flat layout fallback.
    widgets_added : int
        Fields wired into the final layout.  ``0`` on error forms.
    build_report : WidgetBuildReport or None
        Requested -> created -> landed reconciliation of this build,
        with the landed check already run against *widget*.  ``None``
        on error forms, where no build ran.
    """
    widget.form_fields = form_fields
    widget.class_uri = class_uri
    widget.class_metadata = class_metadata
    widget.form_style = form_style
    widget.widgets_created = widgets_created
    widget.widgets_added = widgets_added
    widget.groups_created = groups_created
    widget.build_report = build_report
    widget.creation_timestamp = datetime.now()


def validate_form_contract(widget: QWidget) -> None:
    """
    Raise unless *widget* carries every :data:`FORM_WIDGET_CONTRACT` attribute.

    Checks presence only; values are the writer's responsibility.  Run
    by both ``build_form`` facades on every widget they return,
    including error forms.

    Parameters
    ----------
    widget : QWidget
        A form widget about to be returned to a consumer.

    Raises
    ------
    FormContractError
        If any contract attribute is missing.  The message names the
        widget class and every missing attribute in contract order,
        e.g. ``QWidget is missing 9 of 9 form-widget contract
        attributes: form_fields, class_uri, ...; set them with
        attach_form_contract``.
    """
    missing = [name for name in FORM_WIDGET_CONTRACT if not hasattr(widget, name)]
    if missing:
        raise FormContractError(
            f"{type(widget).__name__} is missing {len(missing)} of "
            f"{len(FORM_WIDGET_CONTRACT)} form-widget contract attributes: "
            f"{', '.join(missing)}; set them with attach_form_contract"
        )
