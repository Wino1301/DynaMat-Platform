"""
Orchestrate ontology-driven form creation from a class URI to a ready-to-render widget.

Role
----
Glue layer between :class:`WidgetFactory` (widget construction),
:class:`LayoutManager` (layout composition), and
:class:`FormDataHandler` (value I/O).  Owns the per-session metadata
cache, tracks :attr:`OntologyManager.reload_count` so cached metadata
stays consistent across ontology reloads, and attaches the full
form-widget contract (:data:`~dynamat.gui.core.form_contract.FORM_WIDGET_CONTRACT`:
``form_fields`` / ``class_uri`` / ``class_metadata`` /
``form_style`` / ``widgets_created`` / ``widgets_added`` /
``groups_created`` / ``build_report`` / ``creation_timestamp``)
through :func:`~dynamat.gui.core.form_contract.attach_form_contract`
on every widget it returns (happy path, fallback, or error).
``build_report`` is the per-build
requested -> created -> landed reconciliation
(:class:`~dynamat.gui.core.widget_ledger.WidgetBuildReport`), the
live debugging signal for "did every property get the widget the
ontology asked for, and is it on screen?".

Ontology Terms
--------------
None referenced by URI.  Consumes :class:`ClassMetadata` and its
embedded :class:`PropertyMetadata` records — the ontology vocabulary
lives one layer up in :mod:`dynamat.ontology.schema.gui_schema_builder`.

Related Modules
---------------
- :mod:`dynamat.gui.core.widget_factory` — produces widgets from
  property metadata and fills the
  :class:`~dynamat.gui.core.widget_ledger.WidgetBuildReport` ledger
  (defined in :mod:`dynamat.gui.core.widget_ledger`) that
  :meth:`FormManager.create_form` completes with the landed check.
- :mod:`dynamat.gui.builders.layout_manager` — composes widgets
  into grouped / tabbed / simple / two-column layouts.  Imported
  lazily in :meth:`FormManager.__init__` because ``gui.builders``
  depends on ``gui.core`` (top-level import would be a true cycle).
- :mod:`dynamat.gui.core.data_handler` — extracts / populates /
  resets form values.
- :mod:`dynamat.gui.core.form_contract` — the form-widget contract
  (attribute names, the :func:`attach_form_contract` writer used here,
  and the :func:`validate_form_contract` check the ``build_form``
  facades run).
- :mod:`dynamat.ontology.manager.OntologyManager` — supplies
  :class:`ClassMetadata` via :meth:`get_class_metadata_for_form`;
  its :attr:`reload_count` sentinel drives cache invalidation here.
- :mod:`dynamat.config` — :data:`Config.USE_METADATA_CACHE` toggle
  governing whether :class:`ClassMetadata` lookups are cached
  between :meth:`FormManager.create_form` calls.

Notes
-----
- Only metadata is cached between calls; full form widgets are not.
  The former form-widget cache was dead code (cache hits triggered
  a rebuild via :meth:`_clone_form`), so it was removed in a
  targeted simplification.  Metadata caching via
  :class:`OntologyManager.get_class_metadata_for_form` is where the
  real speedup lives.
- The empty-layout fallback is triggered by an identity-based landed
  check (:meth:`WidgetBuildReport.reconcile_landed`), not by counting
  Qt input classes.  The former class-inventory count
  (``_count_widgets_in_form``) also counted the sub-widgets inside
  compound widgets — a 52-field ``dyn:Specimen`` form scored 163 —
  and scored forms made only of ``QLabel`` / ``QListWidget`` widgets
  as empty, so it was neither a widget count nor a reliable trigger;
  it was removed with its sole consumer.
"""
from __future__ import annotations

import logging
from datetime import datetime
from enum import Enum
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFormLayout, QLabel, QScrollArea, QVBoxLayout, QWidget,
)

from ...config import Config
from ...ontology import ClassMetadata, OntologyManager
from .data_handler import FormDataHandler
from .form_contract import attach_form_contract
from .form_field import FormField
from .widget_factory import WidgetFactory

logger = logging.getLogger(__name__)


class FormStyle(Enum):
    """Available form layout styles.

    Attributes
    ----------
    GROUPED : str
        Fields organised into collapsible group boxes by ontology
        form groups.
    SIMPLE : str
        Single-column layout without grouping.
    TWO_COLUMN : str
        Two-column layout for wider displays.
    TABBED : str
        Groups displayed as tabs in a tab widget.
    """

    GROUPED = "grouped"
    SIMPLE = "simple"
    TWO_COLUMN = "two_column"
    TABBED = "tabbed"


class FormManager:
    """
    Coordinate ontology-driven form creation from a class URI to a rendered widget.

    Owns a per-session metadata cache that invalidates lazily — on
    the next :meth:`create_form` call — when
    :attr:`OntologyManager.reload_count` indicates the ontology has
    been reloaded since the cache was populated.  Form widgets
    themselves are rebuilt on every call; the previous form-widget
    cache was dead code and has been removed.

    Parameters
    ----------
    ontology_manager : OntologyManager
        The session's ontology manager.

    Attributes
    ----------
    ontology_manager : OntologyManager
        Reference to the ontology manager.
    widget_factory : WidgetFactory
        Builds widgets from property metadata.
    layout_manager : LayoutManager
        Arranges widgets into the selected form style.
    data_handler : FormDataHandler
        Handles value extraction, population, and reset.

    Raises
    ------
    ValueError
        If *ontology_manager* is None.

    Notes
    -----
    - **Form-widget contract**.  Every :class:`QWidget` returned by
      :meth:`create_form` carries the nine
      :data:`~dynamat.gui.core.form_contract.FORM_WIDGET_CONTRACT`
      attributes — ``form_fields``, ``class_uri``,
      ``class_metadata``, ``form_style``, ``widgets_created``,
      ``widgets_added``, ``groups_created``, ``build_report``,
      ``creation_timestamp`` — written by
      :func:`~dynamat.gui.core.form_contract.attach_form_contract`.
      This holds on the happy path, on the
      :meth:`_create_fallback_form` path, and on
      :meth:`_create_error_widget` (``None`` metadata / style /
      report, zero counts).  Downstream consumers read these without
      ``hasattr`` guards; the ``build_form`` facades enforce the
      contract with
      :func:`~dynamat.gui.core.form_contract.validate_form_contract`.
    - **``widgets_created`` vs ``widgets_added``**.  Not the same
      count.  ``widgets_created`` is the number of widgets
      :class:`WidgetFactory` produced for the class; ``widgets_added``
      is the number actually wired into the final layout by
      :class:`LayoutManager` (or by the fallback form).  They agree
      on the happy path post-layout but can diverge if a widget was
      built but skipped during layout.  ``build_report`` names the
      properties behind any gap: ``build_report.not_landed`` lists
      created widgets that are not inside the form, and
      ``build_report.mismatches`` lists properties whose created
      widget type differs from the type the ontology requested.
    - **Metadata caching is gated by** :data:`Config.USE_METADATA_CACHE`.
      When enabled, :class:`ClassMetadata` is fetched from the
      ontology once per distinct class URI and reused across
      :meth:`create_form` calls.  Cache keys are normalised via
      :meth:`NamespaceManager.resolve_prefixed_uri` so the same
      class never occupies two slots under prefixed and full-URI
      aliases.
    - **Cache invalidation**: the metadata cache tracks
      :attr:`OntologyManager.reload_count`.  When the sentinel has
      moved since the last populate, the cache clears before the
      next read.  No manual ``clear_cache()`` call is required after
      ``ontology_manager.reload_ontology()``.
    - **Lazy LayoutManager import**: :class:`LayoutManager` lives in
      ``gui.builders``, which in turn imports from ``gui.core`` — a
      top-level import here would be a true circular.  The
      ``from ..builders import LayoutManager`` inside ``__init__``
      keeps both packages loadable.
    - **``groups_created`` is LayoutManager-owned**: the count
      reflects non-empty groups actually rendered, not the raw count
      of declared groups in :class:`ClassMetadata`.

    Examples
    --------
    ::

        manager = FormManager(ontology)
        form = manager.create_form("dyn:Specimen")
        data = manager.get_form_data(form)
    """

    def __init__(
        self,
        ontology_manager: OntologyManager,
        *,
        provenance_enabled: bool = False,
    ):
        if ontology_manager is None:
            msg = "OntologyManager cannot be None"
            logger.error(msg)
            raise ValueError(msg)

        self.ontology_manager = ontology_manager

        # Specialized components.  LayoutManager lazy-imported to
        # break the gui.core <-> gui.builders cycle.
        self.widget_factory = WidgetFactory(
            ontology_manager, provenance_enabled=provenance_enabled,
        )
        from ..builders import LayoutManager
        self.layout_manager = LayoutManager()
        self.data_handler = FormDataHandler()

        # Metadata cache.  Snapshot the ontology reload counter so
        # we can invalidate lazily when the ontology moves.
        self._metadata_cache: dict[str, ClassMetadata] = {}
        self._cache_reload_count: int = ontology_manager.reload_count

        logger.info("Form manager initialized")

    # ============================================================================
    # MAIN FORM CREATION INTERFACE
    # ============================================================================

    def create_form(
        self,
        class_uri: str,
        style: FormStyle = FormStyle.GROUPED,
        parent: QWidget | None = None,
    ) -> QWidget:
        """
        Build a complete form for *class_uri*.

        Parameters
        ----------
        class_uri : str
            URI of the ontology class (e.g. ``"dyn:Specimen"``).
        style : FormStyle, optional
            Form layout style; defaults to ``GROUPED``.
        parent : QWidget, optional
            Parent widget for the form.

        Returns
        -------
        QWidget
            The form widget with the full form-widget contract
            (:data:`~dynamat.gui.core.form_contract.FORM_WIDGET_CONTRACT`)
            attached: ``form_fields``, ``class_uri``,
            ``class_metadata``, ``form_style``, ``widgets_created``,
            ``widgets_added``, ``groups_created``, ``build_report``,
            ``creation_timestamp``.  On
            ontology-error or build-error an error widget with the
            same attribute shape (safe-default values,
            ``build_report=None``) is returned.

        Notes
        -----
        Starts with an :meth:`_invalidate_if_ontology_reloaded` check
        so a stale metadata-cache entry is dropped before the lookup.

        Widget creation runs inside
        :meth:`WidgetFactory.record_build`, so the returned
        ``build_report`` (a
        :class:`~dynamat.gui.core.widget_ledger.WidgetBuildReport`)
        holds one requested-versus-created record per property.  After
        layout, :meth:`WidgetBuildReport.reconcile_landed` checks by
        object identity that each created widget is a descendant of
        the form.  When *none* landed although widgets were created,
        the build falls back to :meth:`_create_fallback_form` (and
        re-runs the landed check on it) so the user never sees an
        empty form.  A partial loss does not trigger the fallback; it
        is reported instead.

        Logging: one ``INFO`` line per build from
        :meth:`WidgetBuildReport.summary`, e.g.
        ``Form dyn:Specimen: requested 52 -> created 52 (unit_value 28,
        object_combo 13, ...) -> landed 52``, plus one ``WARNING`` from
        :meth:`WidgetBuildReport.problem_summary` naming the
        properties whose created type differs from the requested one,
        that fell back to an error label, whose instance query failed,
        or that did not land.
        """
        try:
            logger.debug(f"Creating form for class: {class_uri} with style: {style.value}")

            self._invalidate_if_ontology_reloaded()

            metadata = self._get_class_metadata(class_uri)
            if metadata is None:
                return self._create_error_widget(f"Could not load metadata for class: {class_uri}")

            logger.debug(
                f"Retrieved metadata for {metadata.name}: {len(metadata.properties)} properties"
            )

            # Build widgets as one recorded build (requested -> created),
            # then lay them out.
            with self.widget_factory.record_build(class_uri) as report:
                widgets = self._create_widgets(metadata)
            if not widgets:
                logger.warning(f"No widgets created for {class_uri}")

            form_widget = self._create_form_by_style(metadata, widgets, style, parent)

            # Landed check by widget identity: a created widget has
            # landed when it is a descendant of the returned form.  If
            # none landed, fall back to a simple QFormLayout so the user
            # still sees every field.  _create_fallback_form itself sets
            # form_fields / groups_created / widgets_added on its
            # returned widget, matching LayoutManager's contract.
            report.reconcile_landed(form_widget)
            if widgets and report.total_landed == 0:
                logger.error(
                    f"Form {class_uri}: none of the {len(widgets)} created widgets "
                    f"landed in the {style.value} layout; building the fallback form"
                )
                form_widget = self._create_fallback_form(metadata, widgets, parent)
                report.reconcile_landed(form_widget)

            report.log_to(logger)

            # Attach the FormManager-owned attributes on top of the
            # LayoutManager (or fallback) attributes.  LayoutManager's
            # form_fields / groups_created / widgets_added flow
            # through unchanged.
            attach_form_contract(
                form_widget,
                class_uri=class_uri,
                class_metadata=metadata,
                form_style=style,
                widgets_created=len(widgets),
                form_fields=form_widget.form_fields,
                groups_created=form_widget.groups_created,
                widgets_added=form_widget.widgets_added,
                build_report=report,
            )

            return form_widget

        except Exception as e:
            logger.error(f"Failed to create form for {class_uri}: {e}", exc_info=True)
            return self._create_error_widget(f"Error creating form: {str(e)}")

    # ============================================================================
    # FORM DATA OPERATIONS
    # ============================================================================

    def get_form_data(
        self, form_widget: QWidget, *, ignore_visibility: bool = False
    ) -> dict[str, Any]:
        """
        Extract data from a form widget.

        Parameters
        ----------
        form_widget : QWidget
            Form produced by :meth:`create_form`.
        ignore_visibility : bool, optional
            When True, include values from fields that are not on
            screen — needed for forms on inactive :class:`QTabWidget`
            tabs or wizard pages not shown yet, where Qt reports hosted
            widgets as not visible.  A field a form rule hid is still
            left out (see :meth:`FormDataHandler.extract_form_data`).

        Returns
        -------
        dict[str, Any]
            Property-URI-keyed data.  Empty dict on extraction failure.
        """
        try:
            return self.data_handler.extract_form_data(
                form_widget, ignore_visibility=ignore_visibility
            )
        except Exception as e:
            logger.error(f"Error getting form data: {e}")
            return {}

    def set_form_data(self, form_widget: QWidget, data: dict[str, Any]) -> bool:
        """
        Populate *form_widget* with values from *data*.

        Parameters
        ----------
        form_widget : QWidget
            Form produced by :meth:`create_form`.
        data : dict[str, Any]
            Property-URI → value payload.

        Returns
        -------
        bool
            True when at least one field was populated successfully
            (see :meth:`FormDataHandler.populate_form_data` for the
            partial-success-truthy contract).
        """
        try:
            return self.data_handler.populate_form_data(form_widget, data)
        except Exception as e:
            logger.error(f"Error setting form data: {e}")
            return False

    def validate_form(self, form_widget: QWidget) -> dict[str, list[str]]:
        """
        Run the form-layer required-fields check.

        Parameters
        ----------
        form_widget : QWidget
            Form to validate.

        Returns
        -------
        dict[str, list[str]]
            Property-URI → list of error messages.  Empty when every
            required field has a value.

        Notes
        -----
        This is *only* a required-fields tripwire — full constraint
        validation is the SHACL save gate,
        :func:`dynamat.gui.parsers.rdf_core.validate_graph`.  See
        :meth:`FormDataHandler.validate_form_data` for the scope
        contract.
        """
        try:
            return self.data_handler.validate_form_data(form_widget)
        except Exception as e:
            logger.error(f"Error validating form: {e}")
            return {"form": [f"Validation error: {e}"]}

    def clear_form(self, form_widget: QWidget) -> bool:
        """
        Reset every field in *form_widget* to its default / empty state.

        Parameters
        ----------
        form_widget : QWidget
            Form produced by :meth:`create_form`.

        Returns
        -------
        bool
            True when the loop completed (individual widget resets
            that fail log warnings but do not abort the clear).

        Notes
        -----
        Delegates per-field to
        :meth:`FormDataHandler.reset_widget_value`, which uses
        per-widget-type semantics (spinboxes to ``minimum()``,
        checkboxes to unchecked, dates to today, etc.) instead of the
        old ``set_widget_value(widget, "")`` approach that silently
        failed on numeric / boolean / date widgets.
        """
        try:
            for form_field in form_widget.form_fields.values():
                self.data_handler.reset_widget_value(form_field.widget)
            return True
        except Exception as e:
            logger.error(f"Error clearing form: {e}")
            return False

    # ============================================================================
    # INTERNAL FORM CREATION
    # ============================================================================

    def _invalidate_if_ontology_reloaded(self) -> None:
        """
        Drop the metadata cache when :attr:`OntologyManager.reload_count` has advanced.

        Called at the top of :meth:`create_form` so a stale cache
        entry never wins.  Matches the sentinel contract documented
        on :attr:`OntologyManager.reload_count`.
        """
        current = self.ontology_manager.reload_count
        if current != self._cache_reload_count:
            logger.info(
                f"Ontology reload detected "
                f"({self._cache_reload_count} -> {current}); invalidating metadata cache"
            )
            self._metadata_cache.clear()
            self._cache_reload_count = current

    def _normalise_cache_key(self, class_uri: str) -> str:
        """
        Normalise *class_uri* to its full form for cache keying.

        Prefixed and full-URI forms of the same class expand to the
        same cache key so the metadata cache never holds both.  Uses
        :class:`NamespaceManager.resolve_prefixed_uri` when a
        namespace manager is available; falls back to the raw string
        when it is not.
        """
        try:
            return str(self.ontology_manager.namespace_manager.resolve_prefixed_uri(class_uri))
        except Exception:
            return class_uri

    def _get_class_metadata(self, class_uri: str) -> ClassMetadata | None:
        """
        Return :class:`ClassMetadata` for *class_uri*, consulting the metadata cache.

        Parameters
        ----------
        class_uri : str
            Ontology class URI (prefixed or full form).

        Returns
        -------
        ClassMetadata or None
            Metadata, or ``None`` when the ontology lookup fails.
            Cache participation is gated on
            :data:`Config.USE_METADATA_CACHE`; keys are normalised
            via :meth:`_normalise_cache_key` so prefixed and full
            forms of the same URI share one slot.
        """
        cache_key = self._normalise_cache_key(class_uri)

        if Config.USE_METADATA_CACHE and cache_key in self._metadata_cache:
            return self._metadata_cache[cache_key]

        try:
            metadata = self.ontology_manager.get_class_metadata_for_form(class_uri)
            if Config.USE_METADATA_CACHE:
                self._metadata_cache[cache_key] = metadata
            return metadata
        except Exception as e:
            logger.error(f"Error getting metadata for {class_uri}: {e}")
            return None

    def _create_widgets(self, metadata: ClassMetadata) -> dict[str, QWidget]:
        """Build widgets for every property in *metadata* via the widget factory."""
        try:
            widgets = self.widget_factory.create_widgets_for_properties(metadata.properties)
            logger.debug(f"Created {len(widgets)} widgets for {metadata.name}")
            return widgets
        except Exception as e:
            logger.error(f"Error creating widgets: {e}")
            return {}

    def _create_form_by_style(
        self,
        metadata: ClassMetadata,
        widgets: dict[str, QWidget],
        style: FormStyle,
        parent: QWidget | None,
    ) -> QWidget:
        """Dispatch to the layout manager based on *style*.  Unknown styles fall back to GROUPED."""
        if style == FormStyle.GROUPED:
            return self.layout_manager.create_grouped_form(metadata.form_groups, widgets, parent)
        if style == FormStyle.SIMPLE:
            return self.layout_manager.create_simple_form(metadata.properties, widgets, parent)
        if style == FormStyle.TWO_COLUMN:
            return self.layout_manager.create_two_column_form(metadata.form_groups, widgets, parent)
        if style == FormStyle.TABBED:
            return self.layout_manager.create_tabbed_form(metadata.form_groups, widgets, parent)

        logger.warning(f"Unknown form style: {style}, using grouped")
        return self.layout_manager.create_grouped_form(metadata.form_groups, widgets, parent)

    def _create_error_widget(self, error_message: str) -> QWidget:
        """
        Render an error as a stand-in form widget.

        Parameters
        ----------
        error_message : str
            Human-readable message displayed to the user.

        Returns
        -------
        QWidget
            A centred red-bordered panel with the full form-widget
            contract populated to safe defaults so downstream
            consumers that introspect the form still work.
        """
        error_widget = QLabel(error_message)
        error_widget.setStyleSheet(
            "color: red;"
            " padding: 20px;"
            " background-color: #2a1a1a;"
            " border: 1px solid red;"
            " border-radius: 5px;"
        )
        error_widget.setWordWrap(True)
        error_widget.setAlignment(Qt.AlignmentFlag.AlignCenter)

        attach_form_contract(
            error_widget,
            class_uri=None,
            class_metadata=None,
            form_style=None,
            widgets_created=0,
            form_fields={},
            groups_created=0,
            widgets_added=0,
            build_report=None,
        )
        return error_widget

    def _create_fallback_form(
        self,
        metadata: ClassMetadata,
        widgets: dict[str, QWidget],
        parent: QWidget | None,
    ) -> QWidget:
        """
        Build a scrollable ``QFormLayout`` when the layout manager produces an empty form.

        Attaches the three LayoutManager-owned attributes
        (``form_fields``, ``groups_created``, ``widgets_added``) on
        the returned widget so the caller in :meth:`create_form` can
        route it through
        :func:`~dynamat.gui.core.form_contract.attach_form_contract`
        without special-casing.  ``groups_created`` is ``0`` (the fallback is
        a flat layout with no groups); ``widgets_added`` equals the
        number of property-widget pairs actually rendered.  Labels
        are built through the shared
        :func:`~dynamat.gui.builders.layout_manager.build_field_label_text`
        so required-field asterisks appear on the fallback path the
        same way they do on the LayoutManager path.

        Parameters
        ----------
        metadata : ClassMetadata
            Class metadata driving the property walk.
        widgets : dict[str, QWidget]
            Property-URI → widget mapping from the factory.
        parent : QWidget, optional
            Qt parent for the outer form widget.

        Returns
        -------
        QWidget

        Notes
        -----
        **M10 — fallback-only ``setParent`` rationale.**  Historically
        this method explicitly re-parented each widget onto
        ``content_widget`` after :meth:`QFormLayout.addRow`.  The
        explicit call is redundant — ``addRow`` already takes
        ownership of the widget — so it was dropped.  LayoutManager
        paths never faced this question because their widgets flow
        through ``addRow`` the same way.  Noted here so a future
        reader wondering why the fallback "looks thinner" than an
        older copy of the file can trace the removal.
        """
        logger.warning("Creating fallback form due to layout failure")

        # Lazy import — shared formatter helper lives in
        # gui.builders, which imports from gui.core.  Module-level
        # import would be a true cycle; this one-shot call site
        # takes the lazy hit.
        from ..builders.layout_manager import build_field_label_text

        form_widget = QWidget(parent)
        layout = QVBoxLayout(form_widget)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)

        content_widget = QWidget()
        content_layout = QFormLayout(content_widget)

        form_fields: dict[str, FormField] = {}
        for prop in metadata.properties:
            if prop.uri not in widgets:
                continue
            widget = widgets[prop.uri]
            label_text = build_field_label_text(prop)
            label = QLabel(label_text)
            content_layout.addRow(label, widget)
            form_fields[prop.uri] = FormField(
                widget=widget,
                property_uri=prop.uri,
                property_metadata=prop,
                group_name="",
                required=prop.is_required,
                label=label_text,
                label_widget=label,
            )

        scroll_area.setWidget(content_widget)
        layout.addWidget(scroll_area)

        # Attach the three LayoutManager-style attributes so the
        # caller in create_form can treat the fallback like any
        # LayoutManager output.
        form_widget.form_fields = form_fields
        form_widget.groups_created = 0
        form_widget.widgets_added = len(form_fields)

        logger.debug(f"Fallback form created with {len(form_fields)} widgets")
        return form_widget

    # ============================================================================
    # CACHE MANAGEMENT
    # ============================================================================

    def clear_cache(self) -> None:
        """
        Drop the metadata cache and reset the reload snapshot.

        Callers normally do *not* need to invoke this — the cache
        self-invalidates on the next :meth:`create_form` when
        :attr:`OntologyManager.reload_count` has moved.  Expose it
        for tests and for the rare callers that want to force a
        fresh metadata fetch without reloading the ontology.
        """
        self._metadata_cache.clear()
        self._cache_reload_count = self.ontology_manager.reload_count
        logger.info("Form manager cache cleared")

    def get_cache_info(self) -> dict[str, Any]:
        """
        Return a diagnostic snapshot of the cache state.

        Returns
        -------
        dict[str, Any]
            Keys: ``cached_metadata``, ``metadata_cache_keys``,
            ``cache_reload_count`` (the sentinel value we snapshotted),
            ``current_reload_count`` (live value on the
            :class:`OntologyManager`).
        """
        return {
            'cached_metadata': len(self._metadata_cache),
            'metadata_cache_keys': list(self._metadata_cache.keys()),
            'cache_reload_count': self._cache_reload_count,
            'current_reload_count': self.ontology_manager.reload_count,
        }

    # ============================================================================
    # UTILITY METHODS
    # ============================================================================

    def get_form_summary(self, form_widget: QWidget) -> dict[str, Any]:
        """
        Return a diagnostic summary of *form_widget* (field counts, types, groups).

        Merges :meth:`FormDataHandler.get_form_summary` output with
        form-level attributes (``class_uri``, ``form_style``,
        ``groups_created``).  Assumes the full form-widget contract
        is attached — which :meth:`create_form` guarantees on every
        path it returns.
        """
        summary: dict[str, Any] = {
            'class_uri': form_widget.class_uri,
            'form_style': form_widget.form_style,
            'has_form_fields': True,
            'total_fields': len(form_widget.form_fields),
            'groups_created': form_widget.groups_created,
        }
        summary.update(self.data_handler.get_form_summary(form_widget))
        return summary

    def reload_form(self, form_widget: QWidget) -> QWidget:
        """
        Rebuild *form_widget* from its original class URI.

        Parameters
        ----------
        form_widget : QWidget
            Form produced by :meth:`create_form` (carries
            ``class_uri`` and ``form_style`` per the form-widget
            contract).

        Returns
        -------
        QWidget
            A newly-built form, or the original when reload fails.
            Form widgets are no longer cached, so the new build
            always reflects the current ontology.
        """
        try:
            class_uri = form_widget.class_uri
            style = form_widget.form_style or FormStyle.GROUPED
            parent = form_widget.parent()

            new_form = self.create_form(class_uri, style, parent)

            logger.info(f"Reloaded form for {class_uri}")
            return new_form

        except Exception as e:
            logger.error(f"Error reloading form: {e}")
            return form_widget
