"""
Build PyQt6 form widgets from ontology property metadata.

Role
----
Centralised widget construction for the ontology-driven form layer.
Reads a :class:`PropertyMetadata` record — the schema layer's
description of one ``dyn:`` property — and returns the appropriate
PyQt6 widget wired with tooltips, constraints, default values, and
(for object properties) ontology-sourced combo-box entries.  The form
builder never touches PyQt widgets directly; every widget in the
platform originates here.

Ontology Terms
--------------
None referenced by URI.  Consumes :class:`PropertyMetadata` fields
sourced from ``dyn:`` property definitions, including
``dyn:hasWidgetType`` (via the ``suggested_widget_type`` property),
``qudt:hasQuantityKind`` (via ``quantity_kind``), and ``dyn:hasUnit``
(via ``default_unit``).  Object-property combo boxes are populated by
delegating to :meth:`DomainQueries.get_instances_of_class` for the
property's ``range_class``; the returned payloads conform to
:class:`dynamat.ontology.types.InstanceResult`.

Related Modules
---------------
- :mod:`dynamat.gui.core.form_manager` — primary consumer; wraps
  :meth:`WidgetFactory.create_widgets_for_properties` in
  :meth:`WidgetFactory.record_build` for every form build, runs the
  landed check, and attaches the resulting
  :class:`~dynamat.gui.core.widget_ledger.WidgetBuildReport` to the
  form widget.
- :mod:`dynamat.gui.builders.customizable_form_builder` — second
  consumer of :meth:`WidgetFactory.record_build`; its per-group
  builders call :meth:`WidgetFactory.create_widget` inside the
  recorded build.
- :mod:`dynamat.gui.core.widget_ledger` — the build ledger types
  (:class:`~dynamat.gui.core.widget_ledger.WidgetBuildRecord`,
  :class:`~dynamat.gui.core.widget_ledger.WidgetBuildReport`) this
  factory fills; imported one way only, the ledger never imports the
  factory.
- :mod:`dynamat.ontology.schema.metadata` — source of
  :class:`PropertyMetadata`; the ``suggested_widget_type`` property
  is the ultimate authority on widget-type decisions.
- :mod:`dynamat.ontology.types` — canonical
  :class:`InstanceResult` shape consumed by object-combo population.
- :mod:`dynamat.ontology.core.NamespaceManager` — used for
  local-name URI matching when selecting object-combo defaults.
- :mod:`dynamat.gui.widgets.base.quantity_value_widget` —
  :class:`QuantityValueWidget` instantiated for measurement
  properties.

Notes
-----
Diagnostics are per build, not per session.  Every build — one
:meth:`WidgetFactory.create_widgets_for_properties` call, one
top-level :meth:`WidgetFactory.create_widget` call, or one
:meth:`WidgetFactory.record_build` block — produces a fresh
:class:`~dynamat.gui.core.widget_ledger.WidgetBuildReport` holding one
:class:`~dynamat.gui.core.widget_ledger.WidgetBuildRecord` per
property: the widget type *requested* by :func:`resolve_widget_type`
against the widget type and class actually *created*.  The report is
kept as :attr:`WidgetFactory.last_build`; the previous build's report
is discarded, so nothing accumulates across forms.  The form layer
then adds the *landed* half of the reconciliation (is each created
widget inside the returned form?) via
:meth:`WidgetBuildReport.reconcile_landed`.
"""
from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypedDict

from PyQt6.QtWidgets import (
    QWidget, QLabel, QLineEdit, QTextEdit, QComboBox,
    QSpinBox, QDoubleSpinBox, QDateEdit, QCheckBox,
    QFrame, QListWidget, QListWidgetItem, QAbstractItemView,
)
from PyQt6.QtCore import Qt, QDate

from ...ontology import PropertyMetadata, OntologyManager, InstanceResult
from ...ontology.core import NamespaceManager
from .data_handler import mark_value_set, track_operator_edits
from .widget_ledger import (
    _ERROR_WIDGET_TYPE,
    _UNRESOLVED_DECISION_PATH,
    _UNRESOLVED_WIDGET_TYPE,
    PopulationOutcome,
    WidgetBuildRecord,
    WidgetBuildReport,
)

logger = logging.getLogger(__name__)


# ============================================================================
# CONSTANTS
# ============================================================================

# Window size for the recent-errors list returned from get_statistics().
# Errors come from the last build only, so this bounds the snapshot size,
# not memory.
_RECENT_ERRORS_WINDOW: int = 5

# Creator used when the requested widget-type key has no entry in
# widget_creators (e.g. an unknown dyn:hasWidgetType string).
_DEFAULT_WIDGET_TYPE: str = 'line_edit'

# Degraded fallbacks: when the creator for a key raises, build the mapped
# type instead of an error label so the field still takes input.  The
# record keeps requested_type != created_type, so the build report flags it.
_DEGRADED_FALLBACKS: dict[str, str] = {'unit_value': 'double_spinbox'}

# Large-value sentinels for spinboxes that have no user-supplied
# maximum.  QSpinBox uses the INT32 max; QDoubleSpinBox uses a
# documented "effectively unbounded" float large enough to exceed
# every physical measurement the platform records.
_UNBOUNDED_INT_MAX: int = sys.maxsize if sys.maxsize < 2_147_483_647 else 2_147_483_647
_UNBOUNDED_DOUBLE_MAX: float = 1e10


# ============================================================================
# STATISTICS TYPES
# ============================================================================

class WidgetConfigurationStats(TypedDict):
    """Static factory configuration snapshot."""
    available_widget_types: list[str]
    ontology_manager_connected: bool


class ComboPopulationStats(TypedDict):
    """Last-build success / failure / empty counts for object-widget population."""
    success: int
    failed: int
    empty: int


class WidgetExecutionStats(TypedDict):
    """Requested / created / landed reconciliation of the last build."""
    build_label: str
    total_widgets: int
    total_landed: int | None
    requested_by_type: dict[str, int]
    created_by_type: dict[str, int]
    mismatches: list[tuple[str, str, str]]
    not_landed: list[str]
    combo_population: ComboPopulationStats


class WidgetHealthStats(TypedDict):
    """Derived health indicators for the last build."""
    build_consistent: bool
    combo_success_rate: float


class WidgetErrorStats(TypedDict):
    """Error-label fallbacks of the last build."""
    total_errors: int
    recent_errors: list[tuple[str, str]]


class WidgetFactoryStatistics(TypedDict):
    """Top-level :meth:`WidgetFactory.get_statistics` payload."""
    configuration: WidgetConfigurationStats
    execution: WidgetExecutionStats
    health: WidgetHealthStats
    errors: WidgetErrorStats


# ============================================================================
# WIDGET TYPE RESOLUTION (pure decision logic)
# ============================================================================

def resolve_widget_type(prop: PropertyMetadata) -> tuple[str, str]:
    """
    Resolve a property's widget type via the factory's priority chain.

    Pure function — no side effects — so the result can be diffed /
    unit-tested independently of the factory's instance state.  Its
    output is the *requested* half of every :class:`WidgetBuildRecord`.

    Parameters
    ----------
    prop : PropertyMetadata
        Property metadata produced by the schema layer.

    Returns
    -------
    tuple[str, str]
        ``(widget_type, decision_path)``.  ``widget_type`` is normally
        one of the keys in :attr:`WidgetFactory.widget_creators`; an
        explicit ``dyn:hasWidgetType`` string can name any key, and an
        unknown one is built with the ``line_edit`` creator (and
        recorded as a mismatch);
        ``decision_path`` is a short stable label recorded as
        :attr:`WidgetBuildRecord.decision_path`.

    Notes
    -----
    Priority order:

    1. Read-only string → ``label`` (overrides anything suggested).
    2. Measurement property (non-empty ``compatible_units``) →
       ``unit_value``.
    3. Object property with ``range_class``:
       functional → ``object_combo``, non-functional →
       ``object_multi_select``.
    4. Object property without ``range_class`` → ``combo``
       (overrides ``suggested_widget_type``, which would emit
       ``object_combo`` but has no instances to populate it with).
    5. Fall through to :attr:`PropertyMetadata.suggested_widget_type`
       — itself a priority resolver that always returns a valid
       widget-type string (ultimately defaulting to ``line_edit``).
    """
    # 1. Read-only string → label
    if prop.is_read_only and prop.data_type == 'string':
        return 'label', 'read_only_string->label'

    # 2. Measurement property with QUDT units
    if prop.compatible_units:
        return 'unit_value', 'has_compatible_units->unit_value'

    # 3–4. Object properties
    if prop.data_type == 'object':
        if prop.range_class:
            if not prop.is_functional:
                return 'object_multi_select', 'object_property_non_functional->object_multi_select'
            return 'object_combo', 'object_property_functional->object_combo'
        return 'combo', 'object_no_range->combo'

    # 5. Delegate to PropertyMetadata.suggested_widget_type
    suggested = prop.suggested_widget_type
    return suggested, f'suggested->{suggested}'


# ============================================================================
# CATALOG DROPDOWNS (object_combo / object_multi_select)
# ============================================================================

def _add_object_combo_items(
    widget: QComboBox, prop: PropertyMetadata, instances: list[InstanceResult],
) -> None:
    """Add the ``"(Select...)"`` entry (optional fields) and one item per instance, URI as data."""
    if not prop.is_required:
        widget.addItem("(Select...)", "")
    for instance in instances:
        widget.addItem(instance['name'], instance['uri'])


def _add_object_list_items(widget: QListWidget, instances: list[InstanceResult]) -> None:
    """Add one list item per instance, URI under ``Qt.ItemDataRole.UserRole``."""
    for instance in instances:
        item = QListWidgetItem(instance['name'])
        item.setData(Qt.ItemDataRole.UserRole, instance['uri'])
        widget.addItem(item)


def _refill_object_combo(
    widget: QComboBox, prop: PropertyMetadata, instances: list[InstanceResult],
) -> None:
    """Refill *widget* from *instances*; keep its selection, or signal the change when it is gone."""
    selected = widget.currentData()
    widget.blockSignals(True)
    try:
        widget.clear()
        _add_object_combo_items(widget, prop, instances)
        index = widget.findData(selected) if selected is not None else 0
        # Restored silently; a selection whose individual is gone is set
        # after unblocking, so the form's rules see the field change.
        widget.setCurrentIndex(index)
    finally:
        widget.blockSignals(False)
    if index < 0 and widget.count():
        widget.setCurrentIndex(0)


def _refill_object_list(widget: QListWidget, instances: list[InstanceResult]) -> None:
    """Refill *widget* from *instances*; keep the selected URIs still present."""
    role = Qt.ItemDataRole.UserRole
    selected = {item.data(role) for item in widget.selectedItems()}
    kept = set()
    widget.blockSignals(True)
    try:
        widget.clear()
        _add_object_list_items(widget, instances)
        for i in range(widget.count()):
            item = widget.item(i)
            if item.data(role) in selected:
                item.setSelected(True)
                kept.add(item.data(role))
    finally:
        widget.blockSignals(False)
    if kept != selected:
        widget.itemSelectionChanged.emit()


def refresh_catalog_fields(root: QWidget, ontology_manager: OntologyManager) -> int:
    """
    Refill every catalog dropdown on the forms under *root* from the current graph.

    For a catalog change made mid-session (a Catalog Editor save or
    delete, after :meth:`OntologyManager.reload_ontology`): the forms
    fill their ``object_combo`` / ``object_multi_select`` widgets once,
    at construction, so a new individual would otherwise not be
    offered.  Everything else on the form is left as typed.  A form is
    any widget under *root* (or *root* itself) carrying the
    ``form_fields`` contract attribute; a catalog field is one whose
    property is an object property with a ``range_class``, rendered as
    a :class:`QComboBox` or :class:`QListWidget` (the
    :func:`resolve_widget_type` rule).  Each range class is queried once.

    A selection still in the graph is restored with signals blocked, so
    no rule fires; one whose individual is gone falls back to the first
    entry (the ``"(Select...)"`` placeholder on an optional field) with
    signals on, so the rules see it.  The refill lists the full range:
    a dependency-rule filter (``gui:filterByClass`` /
    ``gui:excludeClass``) is re-applied afterwards by
    :func:`~dynamat.gui.dependencies.dependency_manager.reapply_filters_on_open_forms`.

    Parameters
    ----------
    root : QWidget
        Page (or any widget) whose forms are refilled.
    ontology_manager : OntologyManager
        Supplies the individuals through
        :meth:`DomainQueries.get_instances_of_class`.

    Returns
    -------
    int
        Number of widgets refilled.
    """
    instances_by_class: dict[str, list[InstanceResult]] = {}
    refilled = 0
    for form in (root, *root.findChildren(QWidget)):
        form_fields = getattr(form, "form_fields", None)
        if not isinstance(form_fields, dict):
            continue
        for field in form_fields.values():
            prop = field.property_metadata
            widget = field.widget
            if prop.data_type != 'object' or not prop.range_class:
                continue
            if not isinstance(widget, (QComboBox, QListWidget)):
                continue
            if prop.range_class not in instances_by_class:
                instances_by_class[prop.range_class] = (
                    ontology_manager.domain_queries.get_instances_of_class(
                        prop.range_class, include_subclasses=True,
                    )
                )
            instances = instances_by_class[prop.range_class]
            if isinstance(widget, QComboBox):
                _refill_object_combo(widget, prop, instances)
            else:
                _refill_object_list(widget, instances)
            refilled += 1
    return refilled


# ============================================================================
# FACTORY
# ============================================================================

class WidgetFactory:
    """
    Build PyQt6 widgets from ontology :class:`PropertyMetadata` records.

    A single factory instance serves every form built through one
    :class:`FormManager` — it owns the ontology reference for
    object-combo population and keeps the reconciliation report of the
    most recent build for debugging.

    Parameters
    ----------
    ontology_manager : OntologyManager
        The session's ontology manager.  Used to query instances of
        an object property's ``range_class`` when populating
        ``object_combo`` / ``object_multi_select`` widgets via
        :meth:`DomainQueries.get_instances_of_class`.
    provenance_enabled : bool, optional
        When True, measurement properties annotated
        ``gui:requiresProvenance true`` render as
        :class:`ProvenancedQuantityValueWidget`.  Default False; only
        the catalog editor opts in.

    Attributes
    ----------
    ontology_manager : OntologyManager
        Reference to the ontology manager.
    provenance_enabled : bool
        See the parameter of the same name.
    widget_creators : dict[str, Callable[[PropertyMetadata], QWidget]]
        Widget-type-name → creator-function dispatch table.  The
        :func:`resolve_widget_type` keys all resolve against this table.
    last_build : WidgetBuildReport or None
        Reconciliation report of the most recent build; ``None`` before
        the first build.  Replaced (not merged) by every build.  Public.

    Notes
    -----
    The factory is *stateful only for diagnostics*, and only for the
    last build.  Every widget goes through one private helper that
    returns the widget together with its
    :class:`~dynamat.gui.core.widget_ledger.WidgetBuildRecord`; the
    record lands in the report of the enclosing build.  A build is
    one :meth:`create_widgets_for_properties` call, one top-level
    :meth:`create_widget` call, or one :meth:`record_build` block
    (which nested calls join rather than replace).  Nothing accumulates
    across builds, so no buffer grows with session length.  Call
    :meth:`get_statistics` for a spec-shaped snapshot of
    :attr:`last_build`.  Widget-type resolution itself is a pure
    function (:func:`resolve_widget_type`) so it can be reused outside
    the class (e.g. from introspection tools).

    :meth:`record_build` and :attr:`last_build` are the public per-build
    surface.  Two form layers consume them:
    :meth:`FormManager.create_form
    <dynamat.gui.core.form_manager.FormManager.create_form>` wraps its
    one :meth:`create_widgets_for_properties` call in a recorded build,
    and :meth:`CustomizableFormBuilder.build_form
    <dynamat.gui.builders.customizable_form_builder.CustomizableFormBuilder.build_form>`
    wraps its per-group loop so every :meth:`create_widget` call a
    group builder makes joins one report.  Both run
    :meth:`~dynamat.gui.core.widget_ledger.WidgetBuildReport.reconcile_landed`
    on the finished form and attach the report as ``form.build_report``.

    Examples
    --------
    One call is one build::

        factory = WidgetFactory(ontology_manager)
        widgets = factory.create_widgets_for_properties(
            class_metadata.properties, parent=form_widget
        )
        print(factory.last_build.summary())
        for record in factory.last_build.mismatches:
            print(record.property_name, record.requested_type, record.created_type)

    Several calls grouped into one labelled build, then the landed
    check against the finished form::

        with factory.record_build("dyn:Specimen") as report:
            for prop in class_metadata.properties:
                widgets[prop.uri] = factory.create_widget(prop)
        form = layout_manager.create_grouped_form(class_metadata.form_groups, widgets)
        report.reconcile_landed(form)
        report.log_to(logger)
    """

    def __init__(
        self,
        ontology_manager: OntologyManager,
        *,
        provenance_enabled: bool = False,
    ):
        self.ontology_manager = ontology_manager
        # When False (default), QV widgets with gui:requiresProvenance true
        # still render as plain QuantityValueWidget.  Only the catalog
        # editor (IndividualManagerWidget) opts in -- everywhere else
        # references catalog values rather than authoring them.
        self.provenance_enabled = provenance_enabled

        self.widget_creators: dict[str, Callable[[PropertyMetadata], QWidget]] = {
            'label': self._create_label_widget,
            'line_edit': self._create_line_edit_widget,
            'text_area': self._create_text_area_widget,
            'combo': self._create_combo_widget,
            'object_combo': self._create_object_combo_widget,
            'object_multi_select': self._create_multi_select_object_widget,
            'spinbox': self._create_spinbox_widget,
            'double_spinbox': self._create_double_spinbox_widget,
            'checkbox': self._create_checkbox_widget,
            'date': self._create_date_widget,
            'unit_value': self._create_quantity_value_widget,
            'specimen_id': self._create_specimen_id_widget,
        }

        # Per-build diagnostics.  last_build is replaced by every build;
        # _active_build is set only while a build is open so nested
        # create_widget calls join it.  _population_outcome carries the
        # instance-query result from _fetch_range_instances back to
        # _create_with_record for the widget currently being built.
        self.last_build: WidgetBuildReport | None = None
        self._active_build: WidgetBuildReport | None = None
        self._population_outcome: PopulationOutcome | None = None

    # ============================================================================
    # PUBLIC API
    # ============================================================================

    @contextmanager
    def record_build(self, label: str = "") -> Iterator[WidgetBuildReport]:
        """
        Group every widget created inside the ``with`` block into one build report.

        On exit the report becomes :attr:`last_build`, replacing the
        previous build.  Calls to :meth:`create_widget` and
        :meth:`create_widgets_for_properties` inside the block add
        their records to this report instead of starting builds of
        their own.  If a build is already open, the block joins it:
        the enclosing report is yielded and *label* is ignored.

        Parameters
        ----------
        label : str, optional
            Build label, normally the class URI of the form being built
            (e.g. ``"dyn:Specimen"``).

        Yields
        ------
        WidgetBuildReport
            The open report.  Its landed check has not run yet; the
            caller runs :meth:`WidgetBuildReport.reconcile_landed` once
            the form widget exists.

        Examples
        --------
        ::

            with factory.record_build("dyn:Specimen") as report:
                widgets = factory.create_widgets_for_properties(props)
            form = layout_manager.create_grouped_form(groups, widgets)
            report.reconcile_landed(form)
        """
        if self._active_build is not None:
            yield self._active_build
            return

        report = WidgetBuildReport(label=label)
        self._active_build = report
        try:
            yield report
        finally:
            self._active_build = None
            self.last_build = report

    def create_widget(self, property_metadata: PropertyMetadata) -> QWidget:
        """
        Create one widget for a property.

        Outside a :meth:`record_build` block the call is a build of its
        own and replaces :attr:`last_build` with a one-record report;
        inside one, the record joins the open build.

        Parameters
        ----------
        property_metadata : PropertyMetadata
            Description of the ontology property.

        Returns
        -------
        QWidget
            The widget instance, ready to be inserted into a layout.
            Errors during creation are caught and replaced with a
            styled error :class:`QLabel` so the form still renders.
        """
        with self.record_build() as report:
            widget, record = self._create_with_record(property_metadata)
            report._add(record, widget)
        return widget

    def create_widgets_for_properties(
        self,
        properties: list[PropertyMetadata],
        parent: QWidget | None = None,
    ) -> dict[str, QWidget]:
        """
        Create widgets for every property in *properties* as one build.

        Parameters
        ----------
        properties : list[PropertyMetadata]
            Properties to render.
        parent : QWidget, optional
            When given, every created widget has its parent set
            immediately.  This prevents Qt from garbage-collecting
            widgets that are not yet in a layout — critical for the
            two-phase "create widgets, then lay out" build flow.

        Returns
        -------
        dict[str, QWidget]
            Property URI → widget mapping.  Failed widgets are
            replaced with error :class:`QLabel` stubs so the returned
            dict always has one entry per input property.

        Notes
        -----
        Opens a :meth:`record_build` block, so :attr:`last_build`
        afterwards holds exactly this call's records (or, when called
        inside an enclosing block, the records join that block's
        report).  Each property is built through the same helper as
        :meth:`create_widget`, not through :meth:`create_widget`
        itself, so no record is counted twice.
        """
        widgets: dict[str, QWidget] = {}

        with self.record_build() as report:
            for prop in properties:
                widget, record = self._create_with_record(prop)
                if parent is not None:
                    widget.setParent(parent)
                report._add(record, widget)
                widgets[prop.uri] = widget

        return widgets

    # ============================================================================
    # PER-PROPERTY RESOLUTION + CREATION
    # ============================================================================

    def _create_with_record(
        self, prop: PropertyMetadata,
    ) -> tuple[QWidget, WidgetBuildRecord]:
        """
        Resolve, create, and style one widget; return it with its build record.

        Never raises.  The shared per-property path behind
        :meth:`create_widget` and :meth:`create_widgets_for_properties`.

        Parameters
        ----------
        prop : PropertyMetadata
            Property to render.

        Returns
        -------
        tuple[QWidget, WidgetBuildRecord]
            The widget handed to the layout and the record describing
            what was requested versus what was built.

        Notes
        -----
        Outcomes, in order of precedence:

        1. :func:`resolve_widget_type` raises → error label,
           ``requested_type='unresolved'``.
        2. Requested key has no creator → built with the
           ``'line_edit'`` creator; ``message`` says so.
        3. Requested creator raises and the key has a degraded
           fallback (:data:`_DEGRADED_FALLBACKS`) → the fallback type
           is built; ``message`` holds the exception text.
        4. Creator (or fallback, or common styling) raises → error
           label, ``created_type='error'``.
        """
        try:
            requested_type, decision_path = resolve_widget_type(prop)
        except Exception as exc:
            logger.error(f"Could not resolve a widget type for {prop.name}: {exc}")
            widget = self._create_error_widget(f"Error: {exc}")
            return widget, WidgetBuildRecord(
                property_uri=prop.uri,
                property_name=prop.name,
                requested_type=_UNRESOLVED_WIDGET_TYPE,
                decision_path=_UNRESOLVED_DECISION_PATH,
                created_type=_ERROR_WIDGET_TYPE,
                created_class=type(widget).__name__,
                is_error=True,
                message=str(exc),
            )

        logger.debug(
            f"Creating widget for {prop.name}: type={requested_type}, "
            f"data_type={prop.data_type}, is_read_only={prop.is_read_only}"
        )

        created_type = requested_type
        message: str | None = None
        if created_type not in self.widget_creators:
            message = f"no creator for {requested_type!r}; used {_DEFAULT_WIDGET_TYPE!r}"
            logger.warning(f"{prop.name}: {message}")
            created_type = _DEFAULT_WIDGET_TYPE

        self._population_outcome = None
        try:
            try:
                widget = self.widget_creators[created_type](prop)
            except Exception as exc:
                fallback = _DEGRADED_FALLBACKS.get(created_type)
                if fallback is None:
                    raise
                message = f"{created_type} creator failed: {exc}"
                logger.warning(f"{prop.name}: {message}; falling back to {fallback}")
                created_type = fallback
                widget = self.widget_creators[created_type](prop)
            self._apply_common_properties(widget, prop)
        except Exception as exc:
            logger.error(f"Failed to create widget for {prop.name}: {exc}")
            widget = self._create_error_widget(f"Error: {exc}")
            return widget, WidgetBuildRecord(
                property_uri=prop.uri,
                property_name=prop.name,
                requested_type=requested_type,
                decision_path=decision_path,
                created_type=_ERROR_WIDGET_TYPE,
                created_class=type(widget).__name__,
                is_error=True,
                message=str(exc),
                population=self._population_outcome,
            )

        return widget, WidgetBuildRecord(
            property_uri=prop.uri,
            property_name=prop.name,
            requested_type=requested_type,
            decision_path=decision_path,
            created_type=created_type,
            created_class=type(widget).__name__,
            message=message,
            population=self._population_outcome,
        )

    # ============================================================================
    # WIDGET CREATION METHODS
    # ============================================================================

    def _create_label_widget(self, prop: PropertyMetadata) -> QLabel:
        """Create a styled QLabel for read-only / derived display fields."""
        widget = QLabel()
        widget.setText("")  # Empty initially; populated by the dependency manager.

        # Match QLineEdit appearance for visual consistency inside grouped forms.
        widget.setFrameShape(QFrame.Shape.StyledPanel)
        widget.setFrameShadow(QFrame.Shadow.Sunken)
        widget.setMinimumHeight(24)

        if prop.description:
            widget.setToolTip(prop.description)

        return widget

    def _create_specimen_id_widget(self, prop: PropertyMetadata) -> QWidget:
        """Create the editable specimen-ID widget (prefix + sequence spin box).

        Selected via ``dyn:hasWidgetType "specimen_id"`` on
        ``dyn:hasSpecimenID``. The ID generation constraint feeds it the
        full generated string; only the sequence number is user-editable.
        Lazy import mirrors :meth:`_create_quantity_value_widget` to keep
        widget-module load order flexible.
        """
        from ...gui.widgets.base.specimen_id_widget import SpecimenIDWidget

        widget = SpecimenIDWidget()
        if prop.description:
            widget.setToolTip(prop.description)
        return widget

    def _create_line_edit_widget(self, prop: PropertyMetadata) -> QLineEdit:
        """Create a single-line text entry with optional max-length and default."""
        widget = QLineEdit()

        if prop.description:
            widget.setToolTip(prop.description)

        if prop.max_length:
            widget.setMaxLength(prop.max_length)

        if prop.default_value is not None:
            widget.setText(str(prop.default_value))

        return widget

    def _create_text_area_widget(self, prop: PropertyMetadata) -> QTextEdit:
        """Create a multi-line text area capped at 100px height."""
        widget = QTextEdit()
        widget.setMaximumHeight(100)

        if prop.description:
            widget.setToolTip(prop.description)

        return widget

    def _create_combo_widget(self, prop: PropertyMetadata) -> QComboBox:
        """Create a non-editable combo populated from ``prop.valid_values``."""
        widget = QComboBox()
        widget.setEditable(False)

        if prop.description:
            widget.setToolTip(prop.description)

        if prop.valid_values:
            for value in prop.valid_values:
                widget.addItem(value, value)

        return widget

    def _fetch_range_instances(self, prop: PropertyMetadata) -> list[InstanceResult]:
        """
        Query instances for *prop*'s ``range_class`` and note the population outcome.

        Shared helper between the single-select
        (:meth:`_create_object_combo_widget`) and multi-select
        (:meth:`_create_multi_select_object_widget`) paths.

        Parameters
        ----------
        prop : PropertyMetadata
            Property with a non-empty ``range_class``.

        Returns
        -------
        list[InstanceResult]
            Instance records with ``uri`` / ``name`` / ``label``;
            possibly empty.  As a side-effect sets
            :attr:`_population_outcome` to ``'success'`` / ``'empty'``
            (or ``'failed'`` before re-raising) so
            :meth:`_create_with_record` can copy it onto the widget's
            :class:`WidgetBuildRecord`.

        Raises
        ------
        Exception
            Re-raised from the domain-query failure.  Callers catch it
            to insert an ``"(Error loading data)"`` placeholder.
        """
        try:
            result = self.ontology_manager.domain_queries.get_instances_of_class(
                prop.range_class, include_subclasses=True
            )
            logger.debug(f"Retrieved {len(result)} instances for {prop.range_class}")
            self._population_outcome = 'success' if result else 'empty'
            return result

        except Exception as e:
            logger.error(
                f"Could not load objects for {prop.name} ({prop.range_class}): {e}",
                exc_info=True,
            )
            self._population_outcome = 'failed'
            raise

    def _create_object_combo_widget(self, prop: PropertyMetadata) -> QComboBox:
        """
        Create a combo populated with instances of ``prop.range_class``.

        Includes an empty ``"(Select...)"`` entry for optional fields.
        Populates display-name text with the URI stored as item data
        so downstream extraction rehydrates the URI directly.  The
        shared :meth:`_fetch_range_instances` helper owns the query
        and notes its outcome for the widget's build record.

        Default-value matching goes through
        :meth:`NamespaceManager.extract_local_name` so a
        ``dyn:Material_A356`` default resolves against a combo item
        stored as the full ``https://…#Material_A356`` URI (matches
        the contract used by
        :meth:`FormDataHandler._set_combo_box_value`).
        """
        widget = QComboBox()
        widget.setEditable(False)

        if prop.description:
            widget.setToolTip(prop.description)

        instances: list[InstanceResult] = []
        failed = False
        try:
            if prop.range_class:
                logger.debug(f"Creating object combo for {prop.name}, range_class={prop.range_class}")
                instances = self._fetch_range_instances(prop)
        except Exception:
            failed = True
        _add_object_combo_items(widget, prop, instances)
        if failed:
            widget.addItem("(Error loading data)", "")
        else:
            logger.debug(f"Loaded {len(instances)} items for {prop.name}")

        # Apply default value — exact URI match first, then local-name match.
        if prop.default_value is not None:
            self._select_combo_default(widget, str(prop.default_value))

        return widget

    def _select_combo_default(self, widget: QComboBox, default_uri: str) -> bool:
        """
        Select a combo item matching *default_uri*.

        Parameters
        ----------
        widget : QComboBox
            The populated combo (item data must be URI strings).
        default_uri : str
            The default to select.  May be a full URI
            (``https://…#X``) or a prefixed short form (``dyn:X``).

        Returns
        -------
        bool
            True when a match was found and selected.

        Notes
        -----
        Matching strategy (first match wins):

        1. Exact item-data match — fast path for identical URIs.
        2. Local-name match via
           :meth:`NamespaceManager.extract_local_name` — handles
           ``dyn:X`` vs ``https://…#X`` round-tripping.  Mirrors the
           contract in :meth:`FormDataHandler._set_combo_box_value`.
        """
        # 1. Exact URI match
        for i in range(widget.count()):
            item_data = widget.itemData(i)
            if item_data and str(item_data) == default_uri:
                widget.setCurrentIndex(i)
                return True

        # 2. Local-name match
        default_local = NamespaceManager.extract_local_name(default_uri)
        for i in range(widget.count()):
            item_data = widget.itemData(i)
            if item_data and NamespaceManager.extract_local_name(str(item_data)) == default_local:
                widget.setCurrentIndex(i)
                return True

        return False

    def _create_multi_select_object_widget(self, prop: PropertyMetadata) -> QListWidget:
        """Create a multi-select list for non-functional object properties (height capped ~5 rows)."""
        widget = QListWidget()
        widget.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        widget.setMaximumHeight(120)

        if prop.description:
            widget.setToolTip(prop.description)

        try:
            if prop.range_class:
                logger.debug(f"Creating multi-select list for {prop.name}, range_class={prop.range_class}")
                _add_object_list_items(widget, self._fetch_range_instances(prop))
                logger.debug(f"Loaded {widget.count()} items for {prop.name}")
        except Exception:
            error_item = QListWidgetItem("(Error loading data)")
            error_item.setData(Qt.ItemDataRole.UserRole, "")
            widget.addItem(error_item)

        return widget

    def _create_spinbox_widget(self, prop: PropertyMetadata) -> QSpinBox:
        """Create an integer spin box with min/max/default from metadata."""
        widget = QSpinBox()
        widget.setMinimum(0)  # Measurements are non-negative by default.
        widget.setMaximum(_UNBOUNDED_INT_MAX)
        widget.setValue(0)

        if prop.description:
            widget.setToolTip(prop.description)

        if prop.min_value is not None:
            widget.setMinimum(int(prop.min_value))

        if prop.max_value is not None:
            widget.setMaximum(int(prop.max_value))

        if prop.default_value is not None:
            widget.setValue(int(prop.default_value))
            mark_value_set(widget)   # the default is a value, 0 included
        track_operator_edits(widget)

        return widget

    def _create_double_spinbox_widget(self, prop: PropertyMetadata) -> QDoubleSpinBox:
        """Create a 6-decimal double spin box with min/max/default from metadata."""
        widget = QDoubleSpinBox()
        widget.setMinimum(0.0)
        widget.setMaximum(_UNBOUNDED_DOUBLE_MAX)
        widget.setDecimals(6)
        widget.setSingleStep(0.1)
        widget.setValue(0.0)

        if prop.description:
            widget.setToolTip(prop.description)

        if prop.min_value is not None:
            widget.setMinimum(float(prop.min_value))

        if prop.max_value is not None:
            widget.setMaximum(float(prop.max_value))

        if prop.default_value is not None:
            widget.setValue(float(prop.default_value))
            mark_value_set(widget)   # the default is a value, 0 included
        track_operator_edits(widget)

        return widget

    def _create_checkbox_widget(self, prop: PropertyMetadata) -> QCheckBox:
        """Create a checkbox, defaulting to ``prop.default_value`` when provided."""
        widget = QCheckBox()

        if prop.description:
            widget.setToolTip(prop.description)

        if prop.default_value is not None:
            widget.setChecked(bool(prop.default_value))

        return widget

    def _create_date_widget(self, prop: PropertyMetadata) -> QDateEdit:
        """Create a calendar-popup date edit defaulting to today."""
        widget = QDateEdit()
        widget.setCalendarPopup(True)
        widget.setDate(QDate.currentDate())

        if prop.description:
            widget.setToolTip(prop.description)

        return widget

    def _create_quantity_value_widget(self, prop: PropertyMetadata) -> QWidget:
        """
        Create a :class:`QuantityValueWidget` for measurement properties.

        Notes
        -----
        The import is deferred to method-call time to preserve the
        current package load order.  ``gui.core`` loads before
        ``gui.widgets`` in :mod:`dynamat.gui` — a top-level import
        here would force the entire widgets subpackage (including
        ``validation_results_dialog`` which in turn imports
        :mod:`dynamat.ontology.validation`) to load partway
        through ``gui.core`` loading.  The lazy import keeps the
        ordering invariant intact.

        Raises instead of degrading: when the property has no
        compatible units (a misconfigured ontology property), or when
        the widget import / construction fails, the exception reaches
        :meth:`_create_with_record`, whose :data:`_DEGRADED_FALLBACKS`
        entry builds a plain double spin box and records the
        ``unit_value -> double_spinbox`` mismatch.  The form keeps
        rendering either way; the difference is that the degradation
        is now visible in the build report instead of silent.

        Raises
        ------
        ValueError
            If the property is not a bounds corridor and has no
            compatible units.
        """
        from ..widgets.base.quantity_value_widget import QuantityValueWidget
        from ..widgets.base.provenanced_quantity_value_widget import (
            ProvenancedQuantityValueWidget,
        )

        compatible_units = prop.compatible_units or []
        default_unit = prop.default_unit

        # Bounds corridors (lower/upper) take priority over both the
        # plain and provenanced point-value widgets, and over the
        # no-units check below: a dimensionless corridor still needs
        # two spinboxes, not a single double spinbox.  is_bounds is set
        # per class from the SHACL shape (see PropertyMetadata.is_bounds)
        # so the same property renders as a point value on dyn:Material
        # but a corridor on dyn:JCParameterBounds.
        if prop.is_bounds:
            from ..widgets.base.bounds_quantity_value_widget import (
                BoundsQuantityValueWidget,
            )

            widget = BoundsQuantityValueWidget(
                default_unit=default_unit,
                available_units=compatible_units,
                property_uri=prop.uri,
                quantity_kind=prop.quantity_kind,
            )
            if prop.description:
                widget.setToolTip(prop.description)
            if prop.min_value is not None:
                widget.setMinimum(prop.min_value)
            if prop.max_value is not None:
                widget.setMaximum(prop.max_value)
            return widget

        if not compatible_units:
            raise ValueError(f"no compatible units for {prop.name}")

        # Catalog-class measurement properties (Material / StrainGauge
        # / future PhaseDescriptor) get the provenance-aware cousin
        # widget so source / citation / contributor / created can be
        # captured up-front.  Selected at form-build time from the
        # gui:requiresProvenance annotation surfaced by the schema
        # builder; the cousin still IS-A QuantityValueWidget so every
        # downstream isinstance dispatch in the dependency / data
        # handler / wizard layers continues to apply.
        widget_class = (
            ProvenancedQuantityValueWidget
            if prop.requires_provenance and self.provenance_enabled
            else QuantityValueWidget
        )

        widget = widget_class(
            default_unit=default_unit,
            available_units=compatible_units,
            property_uri=prop.uri,
            quantity_kind=prop.quantity_kind,
            show_uncertainty=True,
        )
        if widget_class is ProvenancedQuantityValueWidget:
            # The role combo offers the property's roles (dyn:hasValueRoleOrder).
            widget.setRoleChoices(
                prop.value_role_order, prop.value_role, prop.value_role_literature)

        if prop.description:
            widget.setToolTip(prop.description)

        if prop.min_value is not None:
            widget.setMinimum(prop.min_value)
        if prop.max_value is not None:
            widget.setMaximum(prop.max_value)
        # gui:hasDefaultValue, in the default (storage) unit: the value the
        # headless services start from (form_defaults.typed_default types it
        # the same way).  Until 2026-10-19 no form-built measurement field
        # carried a default (the SHPB analysis settings were plain spinboxes).
        if prop.default_value is not None:
            widget.setValue(float(prop.default_value))

        return widget

    def _create_error_widget(self, error_message: str) -> QLabel:
        """Create a red italicised QLabel carrying an error message."""
        widget = QLabel(error_message)
        widget.setStyleSheet("color: red; font-style: italic;")
        return widget

    # ============================================================================
    # UTILITY METHODS
    # ============================================================================

    def _apply_common_properties(self, widget: QWidget, prop: PropertyMetadata) -> None:
        """
        Apply cross-widget styling: minimum width, required-field border, read-only mode.

        Parameters
        ----------
        widget : QWidget
            The freshly created widget.
        prop : PropertyMetadata
            Property metadata; ``is_required`` drives the orange left
            border, ``is_read_only`` drives per-widget-type read-only
            handling (``setReadOnly`` when available — which now
            includes :class:`QuantityValueWidget` via the compound
            setReadOnly cascade added in commit 02be5bc —, disabled
            focus on combo boxes, natural read-only for QLabel).

        Notes
        -----
        The required-field stylesheet is composed cleanly: when the
        widget has no prior stylesheet we skip the leading separator
        so the resulting CSS string starts with the border rule
        directly.  When a prior stylesheet exists (e.g. the red /
        italic styling of an error widget, though those bypass this
        method) the new rule is concatenated with a single ``; ``.
        """
        widget.setMinimumWidth(120)

        if prop.is_required:
            current_style = widget.styleSheet().strip().rstrip(';').strip()
            required_rule = "border-left: 3px solid orange;"
            widget.setStyleSheet(
                f"{current_style}; {required_rule}" if current_style else required_rule
            )

        if prop.is_read_only:
            logger.debug(f"Applying read-only mode to {prop.name} (widget type: {type(widget).__name__})")

            if isinstance(widget, QLabel):
                # QLabel is naturally read-only.
                logger.debug(f"QLabel {prop.name} is naturally read-only")
            elif hasattr(widget, 'setReadOnly'):
                widget.setReadOnly(True)
                logger.debug(f"Set {prop.name} to read-only using setReadOnly()")
            elif isinstance(widget, QComboBox):
                # QComboBox has no setReadOnly — make it non-interactive while still
                # allowing programmatic updates from the dependency engine.
                widget.setEditable(False)
                widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                logger.debug(f"Set QComboBox {prop.name} to non-interactive mode")
            else:
                logger.warning(f"Widget {type(widget).__name__} doesn't support read-only mode directly")

    # ============================================================================
    # STATISTICS METHODS
    # ============================================================================

    def get_statistics(self) -> WidgetFactoryStatistics:
        """
        Return a ``tools/STATISTICS_SPEC.md``-shaped snapshot of the last build.

        Every ``execution`` / ``health`` / ``errors`` value is derived
        from :attr:`last_build`; before the first build they are zero /
        empty.  Nothing is cumulative across builds.

        Returns
        -------
        WidgetFactoryStatistics
            Nested dict with ``configuration`` / ``execution`` /
            ``health`` / ``errors`` sections:

            - ``execution.total_widgets`` — widgets requested (and
              created, error labels included) in the last build.
            - ``execution.total_landed`` — widgets found inside the
              form; ``None`` when the landed check did not run (e.g. a
              bare :meth:`create_widget` call).
            - ``execution.requested_by_type`` /
              ``execution.created_by_type`` — widget-type key → count;
              error labels count as ``'error'``.
            - ``execution.mismatches`` — ``(property_name,
              requested_type, created_type)`` triples.
            - ``execution.not_landed`` — property names.
            - ``execution.combo_population`` — ``success`` /
              ``failed`` / ``empty`` over object-widget instance
              queries.
            - ``health.build_consistent`` — False on any mismatch,
              unlanded widget, or failed instance query.
            - ``health.combo_success_rate`` — fraction of instance
              queries that returned at least one instance (``0.0``
              when none ran).
            - ``errors.recent_errors`` — at most
              :data:`_RECENT_ERRORS_WINDOW` ``(property_name,
              message)`` pairs.

        Notes
        -----
        JSON-serialisable (tuples serialise as lists), as the spec
        requires; ``tests/integration/test_statistics_spec_conformance.py``
        pins the shape after a real form build.
        """
        report = self.last_build if self.last_build is not None else WidgetBuildReport()
        population = report.population_counts
        queried = sum(population.values())
        errors = report.errors

        return {
            'configuration': {
                'available_widget_types': list(self.widget_creators.keys()),
                'ontology_manager_connected': self.ontology_manager is not None,
            },
            'execution': {
                'build_label': report.label,
                'total_widgets': report.total_widgets,
                'total_landed': report.total_landed,
                'requested_by_type': report.requested_by_type,
                'created_by_type': report.created_by_type,
                'mismatches': [
                    (r.property_name, r.requested_type, r.created_type)
                    for r in report.mismatches
                ],
                'not_landed': [r.property_name for r in report.not_landed or []],
                'combo_population': {
                    'success': population['success'],
                    'failed': population['failed'],
                    'empty': population['empty'],
                },
            },
            'health': {
                'build_consistent': not report.has_problems,
                'combo_success_rate': population['success'] / queried if queried else 0.0,
            },
            'errors': {
                'total_errors': len(errors),
                'recent_errors': [
                    (r.property_name, r.message or "") for r in errors
                ][-_RECENT_ERRORS_WINDOW:],
            },
        }
