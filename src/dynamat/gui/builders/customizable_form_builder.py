"""
Form builder variant that supports per-group custom renderers.

Role
----
Specialisation of :class:`OntologyFormBuilder` that swaps the
single-shot :meth:`FormManager.create_form` call for a per-group
dispatch loop.  Used by the SHPB and JC-PINN wizard pages so that
selected groups can be rendered by bespoke widgets while the rest of
the form is still ontology-driven.  Inherits build telemetry,
dependency wiring, error-form fallback, loading mode, ``set_form_data``
loading-mode wrapping, and the 8-attribute form-widget contract from
the parent — the only added affordances are per-group renderer
registration (``register_group_builder``), form-time group filtering
(``include_groups`` / ``exclude_groups``), and a scroll-area toggle.

Ontology Terms
--------------
- ``gui:hasFormGroup`` — the form-group name consumers pass to
  ``register_group_builder`` must match this annotation on the target
  property so the custom renderer picks up the right slot at
  ``build_form`` time.

Related Modules
---------------
- :mod:`dynamat.gui.builders.ontology_form_builder` — base class that
  supplies build telemetry, dependency wiring, error handling, and
  the form-data delegation methods reused unchanged here.
- :mod:`dynamat.gui.builders.group_builder` — abstract base of the
  builders consumers can register per group.
- :mod:`dynamat.gui.builders.default_group_builder` — fallback
  renderer used when no custom builder is registered for a group.
- :mod:`dynamat.gui.builders.layout_manager` — supplies
  :func:`get_group_display_order` for ordering rendered groups.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

from .default_group_builder import DefaultGroupBuilder
from .layout_manager import get_group_display_order
from .ontology_form_builder import OntologyFormBuilder

if TYPE_CHECKING:
    from pathlib import Path

    from ...ontology import OntologyManager
    from ...ontology.schema import PropertyMetadata
    from ..core.widget_factory import WidgetFactory
    from .group_builder import GroupBuilder

logger = logging.getLogger(__name__)


class CustomizableFormBuilder(OntologyFormBuilder):
    """
    Form-builder subclass with pluggable per-group renderers.

    Adds three affordances on top of :class:`OntologyFormBuilder`:
    (1) consumers can register a :class:`GroupBuilder` instance keyed
    by form-group name so that ``build_form`` invokes the custom
    renderer in place of the default ``QGroupBox`` + ``QFormLayout``
    pair; (2) ``build_form`` accepts ``include_groups`` /
    ``exclude_groups`` filters that restrict the rendered group set;
    (3) ``build_form`` accepts a ``use_scroll_area`` toggle for
    nesting inside an outer scroll context.  Every other capability
    (build counters, error widget fallback, dependency wiring,
    loading-mode-wrapped ``set_form_data``, statistics, complexity
    analysis) is inherited unchanged from the parent.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology instance, forwarded to the parent constructor.
    constraint_dir : Path or None, optional
        Constraint-TTL directory, forwarded to the parent constructor.
        See :meth:`OntologyFormBuilder.__init__` for the default-probe
        semantics.

    Attributes
    ----------
    Inherits :attr:`ontology_manager`, :attr:`form_manager`, and
    :attr:`dependency_manager` from :class:`OntologyFormBuilder`.

    _group_builders : dict of str to GroupBuilder
        Registry of per-group custom renderers, keyed by the
        ``gui:hasFormGroup`` annotation value.
    _default_builder : GroupBuilder
        Fallback :class:`DefaultGroupBuilder` instance used when no
        custom renderer is registered for a group.

    See Also
    --------
    OntologyFormBuilder : Base class; consult its docstring for the
        inherited build / data / statistics surface.
    GroupBuilder : Abstract base for custom group renderers.
    DefaultGroupBuilder : Fallback renderer used when no custom builder
        is registered for a group.

    Examples
    --------
    >>> builder = CustomizableFormBuilder(ontology_manager)
    >>> builder.register_group_builder(
    ...     "EquipmentConfiguration",
    ...     EquipmentPropertiesGroupBuilder(builder.widget_factory),
    ... )
    >>> form = builder.build_form("dyn:SHPBTestingConfiguration")

    Notes
    -----
    The ``register_group_builder`` API has no in-tree consumers as of
    2026-04-24 — every SHPB / calibration page uses the default
    renderer for every group.  The hooks are kept as forward-looking
    extension points (e.g., the ``EquipmentPropertiesGroupBuilder``
    sketch documented in ``builders/README.md``) and may be removed
    if no consumer materialises by the next ``builders/`` audit.
    """

    def __init__(
        self,
        ontology_manager: OntologyManager,
        constraint_dir: Path | None = None,
        *,
        provenance_enabled: bool = False,
    ) -> None:
        super().__init__(
            ontology_manager,
            constraint_dir,
            provenance_enabled=provenance_enabled,
        )
        self._group_builders: dict[str, GroupBuilder] = {}
        self._default_builder: GroupBuilder = DefaultGroupBuilder(self.widget_factory)

    @property
    def widget_factory(self) -> WidgetFactory:
        """Shortcut to :attr:`FormManager.widget_factory`."""
        return self.form_manager.widget_factory

    def register_group_builder(self, group_name: str, builder: GroupBuilder) -> None:
        """
        Register a custom :class:`GroupBuilder` for one form group.

        During :meth:`build_form`, each form group is resolved against
        the registry before falling back to :attr:`_default_builder`.

        Parameters
        ----------
        group_name : str
            Name of the form group, matching the ``gui:hasFormGroup``
            annotation on the properties that should be rendered by
            ``builder``.
        builder : GroupBuilder
            Concrete subclass instance responsible for rendering the
            group's container widget and ``FormField`` dict.
        """
        self._group_builders[group_name] = builder

    def unregister_group_builder(self, group_name: str) -> None:
        """
        Remove a previously-registered custom builder.

        No-op if ``group_name`` was never registered.

        Parameters
        ----------
        group_name : str
            Form-group name whose custom builder should be detached.
        """
        self._group_builders.pop(group_name, None)

    def build_form(
        self,
        class_uri: str,
        parent: QWidget | None = None,
        exclude_groups: set[str] | None = None,
        include_groups: set[str] | None = None,
        use_scroll_area: bool = True,
    ) -> QWidget:
        """
        Build a complete form widget for an ontology class.

        Fetches class metadata, applies the ``exclude_groups`` /
        ``include_groups`` filters, and dispatches each surviving group
        to either the caller-registered :class:`GroupBuilder` or the
        :attr:`_default_builder` fallback.  Mirrors the parent's
        try/except shell so that build failures surface through the
        same four channels (log, error counter, embedded error widget,
        internal exception) and never propagate to the caller.

        Parameters
        ----------
        class_uri : str
            Ontology class URI (prefixed or full form) to build a form
            for.  Must be a non-empty string.
        parent : QWidget or None, optional
            Parent widget for the returned container.
        exclude_groups : set of str or None, optional
            Set of form-group names to omit.  Applied before
            ``include_groups``.
        include_groups : set of str or None, optional
            Set of form-group names to keep exclusively; every other
            group is omitted.  Applied after ``exclude_groups``.
        use_scroll_area : bool, default True
            When ``True``, wrap the content widget in a
            :class:`QScrollArea`.  Set to ``False`` when the caller is
            embedding into its own scroll context.

        Returns
        -------
        QWidget
            The populated form widget on success, or the error-form
            widget from :meth:`OntologyFormBuilder._create_error_form`
            on failure.  In both cases the widget carries the
            :class:`FormManager` 8-attribute contract
            (``form_fields``, ``class_uri``, ``class_metadata``,
            ``form_style``, ``layout_style``, ``groups_created``,
            ``widgets_created``, ``widgets_added``); ``form_style``
            and ``layout_style`` are always ``None`` for this builder
            because dispatch is not :class:`FormStyle`-driven.

        Notes
        -----
        Cannot delegate to ``super().build_form`` because the parent
        calls :meth:`FormManager.create_form` which consumes every
        group via the default renderer in one shot — the per-group
        dispatch loop has to live here.  The try/except shell is
        intentionally duplicated rather than extracted into a hook on
        the parent; the duplication is small, the shell is stable,
        and the alternative would couple the parent to a subclass it
        otherwise doesn't know about.
        """
        try:
            logger.info(f"Building customised form for class: {class_uri}")

            if not isinstance(class_uri, str):
                raise ValueError("class_uri must be a string")
            if not class_uri:
                raise ValueError("class_uri cannot be empty")

            metadata = self.ontology_manager.get_class_metadata_for_form(class_uri)

            form_groups = metadata.form_groups
            if exclude_groups:
                form_groups = {
                    k: v for k, v in form_groups.items() if k not in exclude_groups
                }
            if include_groups:
                form_groups = {
                    k: v for k, v in form_groups.items() if k in include_groups
                }

            form_widget = self._build_grouped_form(
                form_groups, parent, use_scroll_area=use_scroll_area
            )

            form_widget.class_uri = class_uri
            form_widget.class_metadata = metadata
            form_widget.form_style = None
            form_widget.layout_style = None

            if self.dependency_manager:
                try:
                    self.dependency_manager.setup_dependencies(form_widget, class_uri)
                    logger.info("TTL-based constraints configured successfully")
                except Exception as exc:
                    logger.error(f"Failed to setup constraints: {exc}")

            self._forms_created_count[class_uri] += 1
            logger.info(f"Customised form built successfully for {class_uri}")
            return form_widget

        except Exception as exc:
            error_msg = f"Failed to build customised form for {class_uri!r}: {exc}"
            logger.error(error_msg, exc_info=True)
            self._form_errors[class_uri] += 1
            return self._create_error_form(error_msg, class_uri)

    def _build_grouped_form(
        self,
        form_groups: dict[str, list[PropertyMetadata]],
        parent: QWidget | None = None,
        use_scroll_area: bool = True,
    ) -> QWidget:
        """Compose the group widgets into a scrollable or flat form container."""
        form_widget = QWidget(parent)
        layout = QVBoxLayout(form_widget)
        layout.setContentsMargins(0, 0, 0, 0)

        content = QWidget()
        content_layout = QVBoxLayout(content)

        all_form_fields: dict = {}
        groups_created = 0

        for group_name in get_group_display_order(form_groups):
            properties = form_groups[group_name]
            if not properties:
                continue

            builder = self._group_builders.get(group_name, self._default_builder)
            group_widget, group_form_fields = builder.build_group(
                group_name, properties, content
            )

            content_layout.addWidget(group_widget)
            all_form_fields.update(group_form_fields)
            groups_created += 1

        content_layout.addStretch()

        if use_scroll_area:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(content)
            layout.addWidget(scroll)
        else:
            layout.addWidget(content)

        form_widget.form_fields = all_form_fields
        form_widget.groups_created = groups_created
        form_widget.widgets_created = len(all_form_fields)
        form_widget.widgets_added = len(all_form_fields)

        return form_widget
