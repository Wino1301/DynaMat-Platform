"""
High-level facade for building PyQt forms from ontology class metadata.

Role
----
Thin coordination layer between UI code and the ontology / form stack.
UI widgets hold one builder instance, call ``build_form(class_uri)``
whenever they need a form rendered, and rely on the builder to apply
constraint dependencies, track per-class build telemetry, and return
a styled error widget instead of raising when a form-build fails.

Ontology Terms
--------------
None referenced by URI. Consumes any class URI the caller supplies
(typically ``dyn:`` prefixed) and delegates URI resolution to
:class:`FormManager` + :class:`OntologyManager`.

Related Modules
---------------
- :mod:`dynamat.ontology` — source of class metadata and URI resolution.
- :mod:`dynamat.gui.core.form_manager` — widget-creation component
  invoked for every ``build_form`` call.
- :mod:`dynamat.gui.core.form_contract` — the form-widget contract;
  this module writes it on the error form and validates every
  ``build_form`` result against it.
- :mod:`dynamat.gui.dependencies.dependency_manager` — optional
  constraint-based dependency wiring, lazy-imported to avoid a circular
  dependency between ``gui.builders`` and ``gui.dependencies``.
- :mod:`dynamat.config` — source of the default constraint-directory
  path used by ``_has_default_constraints``.
"""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any, Literal, TypedDict

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QWidget

from ...config import Config
from ...ontology import ClassMetadata, OntologyManager
from ..core import FormManager, attach_form_contract, validate_form_contract

logger = logging.getLogger(__name__)


# Complexity-score buckets for :meth:`OntologyFormBuilder._calculate_complexity_score`.
_COMPLEXITY_SIMPLE_THRESHOLD = 10
_COMPLEXITY_MODERATE_THRESHOLD = 25


# =============================================================================
# TypedDict shapes for the statistics / info methods.
# Kept local per the "method-specific TypedDicts stay with the method" rule.
# =============================================================================


class _ConfigurationStats(TypedDict):
    """Configuration section of :meth:`OntologyFormBuilder.get_statistics`."""

    dependencies_enabled: bool


class _ExecutionStats(TypedDict):
    """Execution-counter section of :meth:`OntologyFormBuilder.get_statistics`."""

    forms_created: dict[str, int]
    total_forms_created: int
    form_errors: dict[str, int]
    total_errors: int


class _ComponentsInitialized(TypedDict):
    """Per-component initialization flags for the health section."""

    ontology_manager: bool
    form_manager: bool
    dependency_manager: bool


class _HealthStats(TypedDict):
    """Health section of :meth:`OntologyFormBuilder.get_statistics`."""

    components_initialized: _ComponentsInitialized


class _ComponentStats(TypedDict):
    """Passthrough statistics pulled from each sub-component."""

    ontology_stats: dict[str, Any]
    form_manager_cache: dict[str, Any]
    dependency_stats: dict[str, Any]


class OntologyFormBuilderStatistics(TypedDict):
    """Nested statistics tree returned by :meth:`OntologyFormBuilder.get_statistics`."""

    configuration: _ConfigurationStats
    execution: _ExecutionStats
    health: _HealthStats
    component_stats: _ComponentStats


class FormStatistics(TypedDict):
    """Compact per-class success/error summary from :meth:`OntologyFormBuilder.get_form_statistics`."""

    forms_by_class: dict[str, int]
    errors_by_class: dict[str, int]
    success_rate_by_class: dict[str, float]


class ClassInfo(TypedDict):
    """Summary of one ontology class's form-relevant fields."""

    uri: str
    name: str
    label: str
    description: str
    property_count: int
    group_count: int
    is_abstract: bool


class FormComplexity(TypedDict):
    """Complexity profile for one class's form."""

    class_uri: str
    total_properties: int
    form_groups: int
    properties_per_group: dict[str, int]
    complexity_score: Literal["Simple", "Moderate", "Complex"]


class OntologyFormBuilder:
    """
    Facade that coordinates form creation from ontology class metadata.

    Wraps :class:`FormManager` (widget creation) and optionally a
    :class:`DependencyManager` (constraint-based field dependencies) to
    provide a single ``build_form(class_uri)`` entry point. Always-on
    counters track per-class build counts and per-class error counts,
    accessible via :meth:`get_statistics` and :meth:`get_form_statistics`.

    Parameters
    ----------
    ontology_manager : OntologyManager
        The loaded ontology instance used by the wrapped ``FormManager``
        to resolve class URIs and fetch property metadata.
    constraint_dir : Path or None, optional
        Directory containing ``gui_*_rules.ttl`` constraint files. When
        ``None`` (the default), the builder probes
        :attr:`Config.ONTOLOGY_DIR` ``/constraints`` and attaches a
        :class:`DependencyManager` only if matching files are found.

    Attributes
    ----------
    ontology_manager : OntologyManager
        The ontology instance supplied at construction time.
    form_manager : FormManager
        Component that creates individual widgets per property.
    dependency_manager : DependencyManager or None
        Optional constraint-driven dependency wiring; ``None`` when no
        constraint files are available or initialization failed.

    See Also
    --------
    FormManager : Widget creation; writes the form-widget contract.
    dynamat.gui.core.form_contract.FORM_WIDGET_CONTRACT :
        The nine attributes every returned form widget carries.
    dynamat.gui.dependencies.dependency_manager.DependencyManager :
        Optional TTL-driven field-dependency engine.

    Notes
    -----
    - Every widget returned by :meth:`build_form` carries the nine
      :data:`~dynamat.gui.core.form_contract.FORM_WIDGET_CONTRACT`
      attributes: ``form_fields``, ``class_uri``, ``class_metadata``,
      ``form_style``, ``widgets_created``, ``widgets_added``,
      ``groups_created``, ``build_report`` (the per-build requested ->
      created -> landed
      :class:`~dynamat.gui.core.widget_ledger.WidgetBuildReport`), and
      ``creation_timestamp``.  :meth:`FormManager.create_form` writes
      them on the success path; :meth:`_create_error_form` writes the
      full set too (empty ``form_fields``, ``None`` metadata / style /
      report, zero counts).  :meth:`build_form` then runs
      :func:`~dynamat.gui.core.form_contract.validate_form_contract`
      on whichever widget it is about to return, outside its
      error-converting ``try``, so a missing attribute raises
      :class:`~dynamat.gui.core.form_contract.FormContractError`
      instead of becoming an error form.
    - Build failures are surfaced through four channels: (1) a traceback
      logged to the configured handlers (see ``dynamat/cli.py`` —
      ``dynamat.log`` + stdout), (2) the ``_form_errors`` counter
      accessible via :meth:`get_statistics`, (3) a red error widget
      returned to the caller in place of the form, and (4) the
      ``ValueError`` / ``RuntimeError`` raised internally for the outer
      handler to convert. Prior versions emitted a Qt signal on failure
      but had zero connected subscribers; the signal was dropped on
      2026-04-24 and can be reintroduced if a future dashboard or
      telemetry consumer needs it.
    - Statistics / info methods (:meth:`get_statistics`,
      :meth:`get_form_statistics`, :meth:`get_class_info`,
      :meth:`analyze_form_complexity`, :meth:`get_available_classes`,
      :meth:`refresh_ontology`) raise on unexpected failures rather
      than returning sentinel error dicts. The user-facing
      :meth:`build_form` contract is the only path that converts
      exceptions into an embedded error widget.
    """

    def __init__(
        self,
        ontology_manager: OntologyManager,
        constraint_dir: Path | None = None,
        *,
        provenance_enabled: bool = False,
    ) -> None:
        self.ontology_manager = ontology_manager

        # provenance_enabled threads down to WidgetFactory.  When False
        # (default), QV properties annotated gui:requiresProvenance true
        # still render as plain QuantityValueWidget -- only the catalog
        # editor opts in.  See WidgetFactory for the dispatch rationale.
        self.form_manager = FormManager(
            ontology_manager, provenance_enabled=provenance_enabled,
        )

        self._forms_created_count: Counter[str] = Counter()
        self._form_errors: Counter[str] = Counter()

        self.dependency_manager = None
        if constraint_dir or self._has_default_constraints():
            self._init_dependency_manager(constraint_dir)

        logger.info("Ontology form builder initialized")

    def _init_dependency_manager(self, config_path: Path | None) -> None:
        """
        Construct a :class:`DependencyManager` and assign it, or log and skip on failure.

        Shared between ``__init__`` and :meth:`enable_dependencies`. Lazy-imports
        :class:`DependencyManager` to avoid a circular dependency between
        :mod:`gui.builders` and :mod:`gui.dependencies`. Sets
        ``self.dependency_manager`` to ``None`` if construction fails.

        Parameters
        ----------
        config_path : Path or None
            Directory or file the manager should load constraints from.
            ``None`` delegates to :class:`DependencyManager`'s own
            default-probe.
        """
        try:
            from ..dependencies import DependencyManager

            self.dependency_manager = DependencyManager(self.ontology_manager, config_path)
            logger.info("Constraint-based dependency manager initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize dependency manager: {e}")
            self.dependency_manager = None

    def build_form(self, class_uri: str, parent: QWidget | None = None) -> QWidget:
        """
        Build a complete form widget for an ontology class.

        Delegates widget creation to :meth:`FormManager.create_form`,
        optionally wires field dependencies via ``DependencyManager``,
        and updates the internal statistics counters. On failure returns
        a styled error widget (see :meth:`_create_error_form`) rather
        than raising, so callers can embed the result unconditionally.

        Parameters
        ----------
        class_uri : str
            Ontology class URI (prefixed or full form) to build a form
            for. Must be a non-empty string.
        parent : QWidget or None, optional
            Parent widget. Threaded into :meth:`FormManager.create_form`
            so the returned widget is parented atomically at construction
            time.

        Returns
        -------
        QWidget
            The populated form widget on success, or the error-form
            widget from :meth:`_create_error_form` on failure. In both
            cases the widget carries every
            :data:`~dynamat.gui.core.form_contract.FORM_WIDGET_CONTRACT`
            attribute.

        Raises
        ------
        FormContractError
            If the widget about to be returned lacks a contract
            attribute.  A programming error in a form-producing path;
            it is raised to the caller, never converted to an error
            form.
        ValueError
            If ``class_uri`` is empty or not a ``str``. Raised from
            inside the ``try`` block, then converted to an error form
            by the except branch — external callers observe the error
            form, not the exception.
        RuntimeError
            If ``FormManager.create_form`` returns ``None``. Same
            handling as above.
        """

        try:
            logger.info(f"Building form for class: {class_uri}")

            if not isinstance(class_uri, str):
                raise ValueError("class_uri must be a string")
            if not class_uri:
                raise ValueError("class_uri cannot be empty")

            form_widget = self.form_manager.create_form(class_uri, parent=parent)

            if not form_widget:
                raise RuntimeError("FormManager returned None")

            if self.dependency_manager:
                try:
                    self.dependency_manager.setup_dependencies(form_widget, class_uri)
                    logger.info("TTL-based constraints configured successfully")
                except Exception as e:
                    logger.error(f"Failed to setup constraints: {e}")

            self._forms_created_count[class_uri] += 1

            logger.info(f"Form built successfully for {class_uri}")

        except Exception as e:
            error_msg = f"Failed to build form for {class_uri!r}: {e}"
            logger.error(error_msg, exc_info=True)

            self._form_errors[class_uri] += 1

            form_widget = self._create_error_form(error_msg, class_uri)

        # Outside the try: a contract miss is a programming error and
        # must reach the caller, not become an error form.
        validate_form_contract(form_widget)
        return form_widget

    def enable_dependencies(self, config_path: str | Path | None = None) -> None:
        """
        Attach a :class:`DependencyManager` for constraint-based field wiring.

        Replaces ``self.dependency_manager`` with a fresh instance via
        :meth:`_init_dependency_manager`. When ``config_path`` is
        ``None``, :class:`DependencyManager` falls back to its own
        default-constraints probe — matching the behaviour of
        ``__init__``.

        Parameters
        ----------
        config_path : str or Path or None, optional
            Path to the constraint TTL file or directory. Accepts
            ``str`` or ``Path``; ``str`` inputs are coerced to ``Path``.
            ``None`` delegates the default-probe to ``DependencyManager``.
        """
        config_path_obj = Path(config_path) if isinstance(config_path, str) else config_path
        self._init_dependency_manager(config_path_obj)

    def disable_dependencies(self) -> None:
        """Detach the :class:`DependencyManager` (sets it to ``None``)."""
        self.dependency_manager = None
        logger.info("Dependency management disabled")

    def set_loading_mode(self, enabled: bool) -> None:
        """
        Toggle loading mode on the attached :class:`DependencyManager`.

        When enabled, generation constraints are suppressed during bulk
        data loading so that programmatic values (e.g., specimen ID)
        are not overwritten by auto-generators. Visibility, calculation,
        and population constraints remain active.

        No-op when ``self.dependency_manager`` is ``None``.

        Parameters
        ----------
        enabled : bool
            ``True`` to enter loading mode, ``False`` to leave it.
        """
        if self.dependency_manager:
            self.dependency_manager.set_loading_mode(enabled)
            logger.debug(f"Loading mode set to: {enabled}")

    # ============================================================================
    # FORM DATA METHODS (Delegated to FormManager)
    # ============================================================================

    def get_form_data(
        self, form_widget: QWidget, *, ignore_visibility: bool = False
    ) -> dict[str, Any]:
        """
        Extract current form field values as a flat dict.

        Delegates to :meth:`FormManager.get_form_data`.

        Parameters
        ----------
        form_widget : QWidget
            A form widget previously returned by :meth:`build_form`.
        ignore_visibility : bool, default False
            When ``True``, extract values from fields that are not on
            screen (inactive ``QTabWidget`` tabs, a wizard page not
            shown yet); a field a form rule hid is still left out.

        Returns
        -------
        dict of str to Any
            Mapping of property URI to field value; measurement fields
            carry the QuantityValue dict shape described in
            :mod:`dynamat.gui.parsers.rdf_core`.
        """
        return self.form_manager.get_form_data(
            form_widget, ignore_visibility=ignore_visibility
        )

    def set_form_data(self, form_widget: QWidget, data: dict[str, Any]) -> bool:
        """
        Populate form fields from a data dict, suppressing generators.

        Toggles loading mode around the underlying
        :meth:`FormManager.set_form_data` call so that generation
        constraints (e.g., specimen-ID auto-generation) do not overwrite
        values loaded from persisted data. Loading mode is restored in
        the ``finally`` block even if the underlying call raises.

        Once the values are in, and still in loading mode, the
        dependency manager runs one full rule pass
        (:meth:`DependencyManager.run_full_pass`): every rule in
        descending ``gui:priority``, then every calculated field
        settled.  The loaded form therefore does not depend on the
        order of *data*'s keys: a stored calculated value ends equal to
        the value recomputed from the loaded inputs (or cleared when an
        input is missing), and a read-only populated field ends on its
        source's value.  The pass only runs when *form_widget* is the
        form the dependency manager is wired to.

        Parameters
        ----------
        form_widget : QWidget
            Form widget returned by :meth:`build_form`.
        data : dict of str to Any
            Property-URI to value mapping; measurement values may be
            ``QuantityValueDict`` shape or plain numerics.

        Returns
        -------
        bool
            ``True`` on success, ``False`` if ``FormManager`` reported
            a population error.
        """
        self.set_loading_mode(True)
        try:
            result = self.form_manager.set_form_data(form_widget, data)
            dm = self.dependency_manager
            if dm is not None and dm.active_form is form_widget:
                dm.run_full_pass()
            return result
        finally:
            self.set_loading_mode(False)

    def validate_form(self, form_widget: QWidget) -> dict[str, list[str]]:
        """
        Run form-level validation and return any errors by property URI.

        Delegates to :meth:`FormManager.validate_form`.

        Parameters
        ----------
        form_widget : QWidget
            Form widget returned by :meth:`build_form`.

        Returns
        -------
        dict of str to list of str
            Property URI to list of human-readable error strings. Empty
            dict when validation passes.
        """
        return self.form_manager.validate_form(form_widget)

    def clear_form(self, form_widget: QWidget) -> None:
        """
        Reset every field in the form to its default / empty value.

        Delegates to :meth:`FormManager.clear_form`, which uses
        :meth:`FormDataHandler.reset_widget_value` for per-widget-type
        resets (not simple text wipe).

        Parameters
        ----------
        form_widget : QWidget
            Form widget returned by :meth:`build_form`.
        """
        self.form_manager.clear_form(form_widget)

    def is_form_modified(self, form_widget: QWidget, original_data: dict[str, Any]) -> bool:
        """
        Report whether current form values differ from a reference dict.

        Compares the form's extracted data (with visibility filtering)
        against *original_data*; equal-dict means "not modified". The
        comparison uses ``dict ==`` semantics so any key added, removed,
        or with a different value counts as modified.

        Parameters
        ----------
        form_widget : QWidget
            Form widget returned by :meth:`build_form`.
        original_data : dict of str to Any
            Reference values to compare against — typically the dict
            returned by an earlier :meth:`get_form_data` call or loaded
            from persisted state.

        Returns
        -------
        bool
            ``True`` if any field differs from the reference dict.

        Notes
        -----
        Implemented inline rather than delegating to ``FormManager``;
        the previous docstring claimed a ``FormManager.is_form_modified``
        delegation but no such method ever existed — calling this method
        used to raise ``AttributeError`` unconditionally. Fixed once a
        test surfaced the broken delegation (gui/builders test pass,
        2026-05).
        """
        try:
            current = self.get_form_data(form_widget)
            return current != original_data
        except Exception as exc:
            logger.error(f"Error comparing form data: {exc}")
            return False

    # ============================================================================
    # UTILITY METHODS
    # ============================================================================

    def _create_error_form(self, error_message: str, class_uri: str = "") -> QWidget:
        """
        Build a red-styled ``QLabel`` to stand in for a failed form build.

        The label carries the full form-widget contract through
        :func:`~dynamat.gui.core.form_contract.attach_form_contract`:
        the caller's ``class_uri``, empty ``form_fields``, ``None``
        metadata / style / ``build_report``, zero counts, and a
        ``creation_timestamp``.
        """
        error_widget = QLabel(f"Form Creation Error:\n\n{error_message}")
        error_widget.setStyleSheet("""
            color: red;
            padding: 20px;
            background-color: #2a1a1a;
            border: 1px solid red;
            border-radius: 5px;
        """)
        error_widget.setWordWrap(True)
        error_widget.setAlignment(Qt.AlignmentFlag.AlignCenter)

        attach_form_contract(
            error_widget,
            class_uri=class_uri,
            class_metadata=None,
            form_style=None,
            widgets_created=0,
            form_fields={},
            groups_created=0,
            widgets_added=0,
            build_report=None,
        )
        return error_widget

    def get_available_classes(self) -> list[str]:
        """
        List every ontology class URI known to the builder.

        Delegates to :meth:`OntologyManager.get_all_classes`.

        Returns
        -------
        list of str
            Class URIs (prefixed form where the ontology provides them).
        """
        return self.ontology_manager.get_all_classes()

    def get_class_info(self, class_uri: str) -> ClassInfo:
        """
        Return a summary describing one class's form-relevant fields.

        Parameters
        ----------
        class_uri : str
            Ontology class URI.

        Returns
        -------
        ClassInfo
            TypedDict with ``uri``, ``name``, ``label``, ``description``,
            ``property_count``, ``group_count``, ``is_abstract``.
        """
        class_metadata = self.ontology_manager.get_class_metadata_for_form(class_uri)
        return {
            'uri': class_metadata.uri,
            'name': class_metadata.name,
            'label': class_metadata.label,
            'description': class_metadata.description,
            'property_count': len(class_metadata.properties),
            'group_count': len(class_metadata.form_groups),
            'is_abstract': class_metadata.is_abstract,
        }

    def refresh_ontology(self) -> None:
        """
        Clear the form-manager cache and every ontology-level cache.

        Delegates to :meth:`FormManager.clear_cache` for the GUI-layer
        metadata cache, then to :meth:`OntologyManager.clear_caches`
        for the ``MetadataCache`` + ``SPARQLExecutor`` query cache.

        Notes
        -----
        Consumers wanting full reload semantics (reparse TTL from disk)
        should prefer :meth:`OntologyManager.reload_ontology` which
        rebuilds the graph and bumps the ``reload_count`` sentinel. This
        method performs only cache invalidation. The sentinel is not
        bumped, but every cache that watches it is also directly cleared
        here, so no downstream cache is left stale.
        """
        logger.info("Refreshing ontology and clearing caches")
        self.form_manager.clear_cache()
        self.ontology_manager.clear_caches()

    def get_statistics(self) -> OntologyFormBuilderStatistics:
        """
        Return a nested statistics tree.

        Aggregates:

        - ``configuration``: whether dependencies are enabled.
        - ``execution``: per-class form-build counts, total builds,
          per-class error counts, total errors.
        - ``health``: boolean map of which sub-components initialized.
        - ``component_stats``: stats pulled from ``OntologyManager``,
          ``FormManager`` cache info, and ``DependencyManager``.

        Returns
        -------
        OntologyFormBuilderStatistics
            Fully-populated TypedDict; see the category breakdown above.
        """
        ontology_stats = self.ontology_manager.get_statistics()
        form_manager_cache = self.form_manager.get_cache_info()
        dependency_stats = self.dependency_manager.get_statistics() if self.dependency_manager else {}

        return {
            'configuration': {
                'dependencies_enabled': self.dependency_manager is not None,
            },
            'execution': {
                'forms_created': dict(self._forms_created_count),
                'total_forms_created': sum(self._forms_created_count.values()),
                'form_errors': dict(self._form_errors),
                'total_errors': sum(self._form_errors.values()),
            },
            'health': {
                'components_initialized': {
                    'ontology_manager': self.ontology_manager is not None,
                    'form_manager': self.form_manager is not None,
                    'dependency_manager': self.dependency_manager is not None,
                },
            },
            'component_stats': {
                'ontology_stats': ontology_stats,
                'form_manager_cache': form_manager_cache,
                'dependency_stats': dependency_stats,
            },
        }

    def get_form_statistics(self) -> FormStatistics:
        """
        Return a compact per-class success/error summary.

        Returns
        -------
        FormStatistics
            TypedDict with ``forms_by_class``, ``errors_by_class``, and
            ``success_rate_by_class`` (a dict of class URI to
            ``created / (created + errors)``, only for classes with
            at least one successful build).
        """
        return {
            'forms_by_class': dict(self._forms_created_count),
            'errors_by_class': dict(self._form_errors),
            'success_rate_by_class': {
                class_uri: created / (created + self._form_errors[class_uri])
                for class_uri, created in self._forms_created_count.items()
                if created > 0
            },
        }

    def analyze_form_complexity(self, class_uri: str) -> FormComplexity:
        """
        Return a complexity profile for one class's form.

        Fetches class metadata and computes a profile with total
        property count, group count, per-group property counts, and a
        categorical complexity score (``Simple`` / ``Moderate`` /
        ``Complex``) via :meth:`_calculate_complexity_score`.

        Parameters
        ----------
        class_uri : str
            Ontology class URI.

        Returns
        -------
        FormComplexity
            TypedDict with ``class_uri``, ``total_properties``,
            ``form_groups``, ``properties_per_group``, and
            ``complexity_score``.
        """
        metadata = self.ontology_manager.get_class_metadata_for_form(class_uri)

        return {
            'class_uri': class_uri,
            'total_properties': len(metadata.properties),
            'form_groups': len(metadata.form_groups),
            'properties_per_group': {
                group: len(props) for group, props in metadata.form_groups.items()
            },
            'complexity_score': self._calculate_complexity_score(metadata),
        }

    def _calculate_complexity_score(
        self, metadata: ClassMetadata
    ) -> Literal["Simple", "Moderate", "Complex"]:
        """Bucket a class by property count against the module-level thresholds."""
        total_props = len(metadata.properties)

        if total_props < _COMPLEXITY_SIMPLE_THRESHOLD:
            return "Simple"
        elif total_props < _COMPLEXITY_MODERATE_THRESHOLD:
            return "Moderate"
        else:
            return "Complex"

    # ============================================================================
    # CONSTRAINT MANAGEMENT API
    # ============================================================================

    def reload_constraints(self) -> None:
        """Reload constraints from TTL via :meth:`DependencyManager.reload_constraints`."""
        if self.dependency_manager:
            self.dependency_manager.reload_constraints()
            logger.info("Constraints reloaded")

    def _has_default_constraints(self) -> bool:
        """Probe :attr:`Config.ONTOLOGY_DIR` ``/constraints`` for ``gui_*_rules.ttl`` files."""
        default_dir = Config.ONTOLOGY_DIR / "constraints"
        return default_dir.exists() and any(default_dir.glob("gui_*_rules.ttl"))
