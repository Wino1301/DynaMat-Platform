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
- :mod:`dynamat.gui.core.form_manager` — primary consumer; calls
  :meth:`WidgetFactory.create_widgets_for_properties` as part of
  every form build.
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
"""
from __future__ import annotations

import logging
import sys
from collections import Counter
from typing import Any, Callable, Dict, List, Tuple, TypedDict

from PyQt6.QtWidgets import (
    QWidget, QLabel, QLineEdit, QTextEdit, QComboBox,
    QSpinBox, QDoubleSpinBox, QDateEdit, QCheckBox,
    QFrame, QListWidget, QListWidgetItem, QAbstractItemView,
)
from PyQt6.QtCore import Qt, QDate

from ...ontology import PropertyMetadata, OntologyManager, InstanceResult
from ...ontology.core import NamespaceManager

logger = logging.getLogger(__name__)


# ============================================================================
# CONSTANTS
# ============================================================================

# Window size for the rolling recent-errors buffer returned from
# get_statistics().  Keeps the snapshot small enough for logs while
# still surfacing the most recent failures.
_RECENT_ERRORS_WINDOW: int = 5

# Cap on the _creation_errors log so long-running sessions building
# many forms cannot leak memory via accumulated error tuples.
_CREATION_ERRORS_LIMIT: int = 100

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
    available_widget_types: List[str]
    ontology_manager_connected: bool


class ComboPopulationStats(TypedDict):
    """Success / failure / empty counts for object-combo population."""
    success: int
    failed: int
    empty: int


class WidgetExecutionStats(TypedDict):
    """Dynamic per-call tallies for widget creation."""
    widgets_created: Dict[str, int]
    total_widgets: int
    widget_type_determinations: Dict[str, int]
    combo_population: ComboPopulationStats


class WidgetHealthStats(TypedDict):
    """Derived health indicators."""
    creation_errors: int
    combo_success_rate: float


class WidgetErrorStats(TypedDict):
    """Error history and recent-error window."""
    total_errors: int
    recent_errors: List[Tuple[str, str]]


class WidgetFactoryStatistics(TypedDict):
    """Top-level :meth:`WidgetFactory.get_statistics` payload."""
    configuration: WidgetConfigurationStats
    execution: WidgetExecutionStats
    health: WidgetHealthStats
    errors: WidgetErrorStats


# ============================================================================
# WIDGET TYPE RESOLUTION (pure decision logic)
# ============================================================================

def resolve_widget_type(prop: PropertyMetadata) -> Tuple[str, str]:
    """
    Resolve a property's widget type via the factory's priority chain.

    Pure function — no side effects, no stats tracking — so the
    result can be diffed / unit-tested independently of the factory's
    instance state.

    Parameters
    ----------
    prop : PropertyMetadata
        Property metadata produced by the schema layer.

    Returns
    -------
    tuple[str, str]
        ``(widget_type, decision_path)``.  ``widget_type`` is one of
        the keys in :attr:`WidgetFactory.widget_creators`;
        ``decision_path`` is a short stable label suitable for
        statistics aggregation.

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
# FACTORY
# ============================================================================

class WidgetFactory:
    """
    Build PyQt6 widgets from ontology :class:`PropertyMetadata` records.

    A single factory instance is used for every form in an
    :class:`OntologyManager` session — it owns the ontology reference
    for object-combo population and accumulates per-call statistics
    for health / debugging dashboards.

    Parameters
    ----------
    ontology_manager : OntologyManager
        The session's ontology manager.  Used to query instances of
        an object property's ``range_class`` when populating
        ``object_combo`` / ``object_multi_select`` widgets via
        :meth:`DomainQueries.get_instances_of_class`.

    Attributes
    ----------
    ontology_manager : OntologyManager
        Reference to the ontology manager.
    widget_creators : dict[str, Callable[[PropertyMetadata], QWidget]]
        Widget-type-name → creator-function dispatch table.  The
        :func:`resolve_widget_type` keys all resolve against this table.

    Notes
    -----
    The factory is *stateful only for diagnostics* — statistics
    counters track every widget created and every combo population
    attempt.  Call :meth:`get_statistics` for a structured snapshot.
    Widget-type resolution itself is a pure function
    (:func:`resolve_widget_type`) so it can be reused outside the
    class (e.g. from introspection tools).

    The ``_creation_errors`` log is bounded — once it exceeds
    :data:`_CREATION_ERRORS_LIMIT` entries the oldest are dropped so
    long-running sessions cannot leak memory through accumulated
    failures.

    Examples
    --------
    ::

        factory = WidgetFactory(ontology_manager)
        widgets = factory.create_widgets_for_properties(
            class_metadata.properties, parent=form_widget
        )
        stats = factory.get_statistics()
        print(f"Created {stats['execution']['total_widgets']} widgets")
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

        self.widget_creators: Dict[str, Callable[[PropertyMetadata], QWidget]] = {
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

        # Statistics (always-on)
        self._widget_creation_counts: Counter[str] = Counter()
        self._widget_type_determinations: Counter[str] = Counter()
        self._combo_population: Counter[str] = Counter()
        self._creation_errors: List[Tuple[str, str]] = []

    # ============================================================================
    # PUBLIC API
    # ============================================================================

    def create_widget(self, property_metadata: PropertyMetadata) -> QWidget:
        """
        Create one widget for a property.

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
        try:
            widget_type, decision_path = resolve_widget_type(property_metadata)
            self._widget_type_determinations[decision_path] += 1

            logger.debug(
                f"Creating widget for {property_metadata.name}: "
                f"type={widget_type}, data_type={property_metadata.data_type}, "
                f"is_read_only={property_metadata.is_read_only}"
            )

            creator_func = self.widget_creators.get(widget_type, self._create_line_edit_widget)
            widget = creator_func(property_metadata)

            self._apply_common_properties(widget, property_metadata)
            self._widget_creation_counts[widget_type] += 1

            return widget

        except Exception as e:
            logger.error(f"Failed to create widget for {property_metadata.name}: {e}")
            self._record_creation_error(property_metadata.name, str(e))
            return self._create_error_widget(f"Error: {str(e)}")

    def create_widgets_for_properties(
        self,
        properties: List[PropertyMetadata],
        parent: QWidget | None = None,
    ) -> Dict[str, QWidget]:
        """
        Create widgets for every property in *properties*.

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
        """
        widgets: Dict[str, QWidget] = {}

        for prop in properties:
            try:
                widget = self.create_widget(prop)
                if parent:
                    widget.setParent(parent)
                widgets[prop.uri] = widget
                logger.debug(f"Created widget for {prop.name} (parent: {widget.parent() is not None})")

            except Exception as e:
                logger.error(f"Failed to create widget for {prop.name}: {e}")
                error_widget = self._create_error_widget(f"Error: {prop.name}")
                if parent:
                    error_widget.setParent(parent)
                widgets[prop.uri] = error_widget

        logger.info(f"Created {len(widgets)} widgets (all with proper parents)")
        return widgets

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

    def _fetch_range_instances(self, prop: PropertyMetadata) -> List[InstanceResult]:
        """
        Query instances for *prop*'s ``range_class`` and update combo stats.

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
            Instance records with ``uri`` / ``name`` / ``label``.
            Returns an empty list on query failure; the caller should
            insert an ``"(Error loading data)"`` placeholder.  Updates
            :attr:`_combo_population` success / failed / empty
            counters as a side-effect so the caller does not need to.

        Raises
        ------
        RuntimeError
            Re-raised from domain-query failure.  Caller catches to
            surface the error-placeholder UI.
        """
        try:
            result = self.ontology_manager.domain_queries.get_instances_of_class(
                prop.range_class, include_subclasses=True
            )
            logger.debug(f"Retrieved {len(result)} instances for {prop.range_class}")

            if result:
                self._combo_population['success'] += 1
            else:
                self._combo_population['empty'] += 1

            return result

        except Exception as e:
            logger.error(
                f"Could not load objects for {prop.name} ({prop.range_class}): {e}",
                exc_info=True,
            )
            self._combo_population['failed'] += 1
            raise

    def _create_object_combo_widget(self, prop: PropertyMetadata) -> QComboBox:
        """
        Create a combo populated with instances of ``prop.range_class``.

        Includes an empty ``"(Select...)"`` entry for optional fields.
        Populates display-name text with the URI stored as item data
        so downstream extraction rehydrates the URI directly.  The
        shared :meth:`_fetch_range_instances` helper owns the query +
        combo-population stats accounting.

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

        if not prop.is_required:
            widget.addItem("(Select...)", "")

        try:
            if prop.range_class:
                logger.debug(f"Creating object combo for {prop.name}, range_class={prop.range_class}")
                for instance in self._fetch_range_instances(prop):
                    widget.addItem(instance['name'], instance['uri'])
                logger.debug(f"Loaded {widget.count() - 1} items for {prop.name}")
        except Exception:
            widget.addItem("(Error loading data)", "")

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
                for instance in self._fetch_range_instances(prop):
                    item = QListWidgetItem(instance['name'])
                    item.setData(Qt.ItemDataRole.UserRole, instance['uri'])
                    widget.addItem(item)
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
        :mod:`dynamat.gui.core.form_validator`) to load partway
        through ``gui.core`` loading.  The lazy import keeps the
        ordering invariant intact.

        Falls back to a plain double spin box when the property has
        no compatible units — this only happens for misconfigured
        ontology properties, but the fallback keeps the form
        rendering instead of crashing.
        """
        try:
            from ..widgets.base.quantity_value_widget import QuantityValueWidget
            from ..widgets.base.provenanced_quantity_value_widget import (
                ProvenancedQuantityValueWidget,
            )

            compatible_units = prop.compatible_units or []
            default_unit = prop.default_unit

            # Bounds corridors (lower/upper) take priority over both the
            # plain and provenanced point-value widgets, and over the
            # no-units fallback below: a dimensionless corridor still needs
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
                logger.warning(f"No compatible units for {prop.name}, falling back to double spinbox")
                return self._create_double_spinbox_widget(prop)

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

            if prop.description:
                widget.setToolTip(prop.description)

            if prop.min_value is not None:
                widget.setMinimum(prop.min_value)
            if prop.max_value is not None:
                widget.setMaximum(prop.max_value)

            return widget

        except Exception as e:
            logger.error(f"Failed to create unit value widget for {prop.name}: {e}")
            return self._create_double_spinbox_widget(prop)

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

    def _record_creation_error(self, prop_name: str, message: str) -> None:
        """
        Append a creation error, trimming the log to :data:`_CREATION_ERRORS_LIMIT`.

        Bounded-buffer behaviour keeps long-running sessions from
        leaking memory through accumulated per-form error tuples.
        """
        self._creation_errors.append((prop_name, message))
        if len(self._creation_errors) > _CREATION_ERRORS_LIMIT:
            # Drop the oldest overflow entries in one slice.
            self._creation_errors = self._creation_errors[-_CREATION_ERRORS_LIMIT:]

    # ============================================================================
    # STATISTICS METHODS
    # ============================================================================

    def get_statistics(self) -> WidgetFactoryStatistics:
        """
        Return a structured statistics snapshot for debugging and dashboards.

        Returns
        -------
        WidgetFactoryStatistics
            Nested dict with ``configuration`` / ``execution`` /
            ``health`` / ``errors`` sections.  The ``combo_success_rate``
            in ``health`` is the fraction of combo-populations that
            returned non-empty results.  The ``recent_errors`` field
            holds at most :data:`_RECENT_ERRORS_WINDOW` entries.

        Notes
        -----
        Mirrors the shape of
        :class:`dynamat.ontology.core.ontology_loader.LoaderStatistics`
        so consumers can branch on a stable schema.
        """
        combo_total = (self._combo_population['success']
                       + self._combo_population['failed']
                       + self._combo_population['empty'])
        combo_rate = (self._combo_population['success'] / combo_total) if combo_total > 0 else 0.0

        return {
            'configuration': {
                'available_widget_types': list(self.widget_creators.keys()),
                'ontology_manager_connected': self.ontology_manager is not None,
            },
            'execution': {
                'widgets_created': dict(self._widget_creation_counts),
                'total_widgets': sum(self._widget_creation_counts.values()),
                'widget_type_determinations': dict(self._widget_type_determinations),
                'combo_population': {
                    'success': self._combo_population['success'],
                    'failed': self._combo_population['failed'],
                    'empty': self._combo_population['empty'],
                },
            },
            'health': {
                'creation_errors': len(self._creation_errors),
                'combo_success_rate': combo_rate,
            },
            'errors': {
                'total_errors': len(self._creation_errors),
                'recent_errors': self._creation_errors[-_RECENT_ERRORS_WINDOW:],
            },
        }

    def get_widget_type_coverage(self) -> Dict[str, int]:
        """Return widget-type-name → creation-count for widgets actually produced."""
        return dict(self._widget_creation_counts)
