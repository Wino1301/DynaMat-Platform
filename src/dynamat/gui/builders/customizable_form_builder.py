"""
Form builder variant that supports per-group custom renderers.

Role
----
Specialisation of :class:`OntologyFormBuilder` that swaps the
single-shot :meth:`FormManager.create_form` call for a per-group
dispatch loop.  Used by the SHPB and PINN wizard pages so that
selected groups can be rendered by bespoke widgets while the rest of
the form is still ontology-driven.  Inherits build telemetry,
dependency wiring, error-form fallback, loading mode, and
``set_form_data`` loading-mode wrapping from the parent, and returns
widgets carrying the same nine-attribute form-widget contract
(:data:`~dynamat.gui.core.form_contract.FORM_WIDGET_CONTRACT`) — the
only added affordances are per-group renderer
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
  :func:`get_group_display_order` for ordering rendered groups (a
  delegate to :func:`dynamat.ontology.schema.metadata.order_form_groups`).
- :mod:`dynamat.gui.core.form_contract` — :func:`attach_form_contract`
  writes the contract on the per-group form;
  :func:`validate_form_contract` checks every ``build_form`` result.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

from ..core import attach_form_contract, validate_form_contract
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
            on failure.  In both cases the widget carries every
            :data:`~dynamat.gui.core.form_contract.FORM_WIDGET_CONTRACT`
            attribute (``form_fields``, ``class_uri``,
            ``class_metadata``, ``form_style``, ``widgets_created``,
            ``widgets_added``, ``groups_created``, ``build_report``,
            ``creation_timestamp``).  ``form_style`` is always
            ``None`` for this builder because dispatch is not
            :class:`FormStyle`-driven; the error form carries
            ``build_report=None``.

        Raises
        ------
        FormContractError
            If the widget about to be returned lacks a contract
            attribute (a programming error, e.g. a
            :meth:`_build_grouped_form` change that stops setting a
            layout-owned attribute).  Raised to the caller, never
            converted to an error form.

        Notes
        -----
        The group loop runs inside
        :meth:`WidgetFactory.record_build`, so every widget a group
        builder obtains from the shared factory (``create_widget`` /
        ``create_widgets_for_group``) is recorded in one
        :class:`~dynamat.gui.core.widget_ledger.WidgetBuildReport`.
        After the loop, the report's landed check runs against the
        finished form and one summary line is logged, the same as on
        the :meth:`FormManager.create_form` path.  The contract is
        then written through
        :func:`~dynamat.gui.core.form_contract.attach_form_contract`
        (the same writer :class:`FormManager` uses), passing through
        the three layout-owned attributes :meth:`_build_grouped_form`
        set.  ``widgets_created`` is the report's widget count
        (widgets the factory produced); ``widgets_added`` is the
        number of ``FormField`` entries the group builders returned.
        Widgets a custom group builder constructs without the factory
        are outside the report.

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

            # One recorded build: every factory.create_widget call made
            # by the group builders joins this report.
            with self.widget_factory.record_build(class_uri) as report:
                form_widget = self._build_grouped_form(
                    form_groups, parent, use_scroll_area=use_scroll_area
                )
            report.reconcile_landed(form_widget)
            report.log_to(logger)

            attach_form_contract(
                form_widget,
                class_uri=class_uri,
                class_metadata=metadata,
                form_style=None,
                widgets_created=report.total_widgets,
                form_fields=form_widget.form_fields,
                groups_created=form_widget.groups_created,
                widgets_added=form_widget.widgets_added,
                build_report=report,
            )

            if self.dependency_manager:
                try:
                    self.dependency_manager.setup_dependencies(form_widget, class_uri)
                    logger.info("TTL-based constraints configured successfully")
                except Exception as exc:
                    logger.error(f"Failed to setup constraints: {exc}")

            self._forms_created_count[class_uri] += 1
            logger.info(f"Customised form built successfully for {class_uri}")

        except Exception as exc:
            error_msg = f"Failed to build customised form for {class_uri!r}: {exc}"
            logger.error(error_msg, exc_info=True)
            self._form_errors[class_uri] += 1
            form_widget = self._create_error_form(error_msg, class_uri)

        # Outside the try: a contract miss is a programming error and
        # must reach the caller, not become an error form.
        validate_form_contract(form_widget)
        return form_widget

    def _build_grouped_form(
        self,
        form_groups: dict[str, list[PropertyMetadata]],
        parent: QWidget | None = None,
        use_scroll_area: bool = True,
    ) -> QWidget:
        """
        Compose the group widgets into a scrollable or flat form container.

        Sets the three layout-owned attributes (``form_fields``,
        ``groups_created``, ``widgets_added``) on the returned widget,
        like the :class:`LayoutManager` entry points; :meth:`build_form`
        passes them through
        :func:`~dynamat.gui.core.form_contract.attach_form_contract`.
        """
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
        form_widget.widgets_added = len(all_form_fields)

        return form_widget
