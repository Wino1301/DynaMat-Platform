"""
Domain-agnostic base for wizard pages — used by SHPB and calibration alike.

Role
----
Common scaffolding for any page in a DynaMat wizard. Provides state
access (state type is duck-typed; SHPB and calibration wizards each
pass their own state class), layout helpers, an ontology-aware plot
factory, form-data save/restore via a class-attribute hook, RDF
graph construction from form data, cumulative SHACL validation
(graphs from prior pages merge into the current page's validation
context), and Qt dialog conveniences.

Already domain-agnostic: consumed directly by 3 calibration pages
and by :class:`~dynamat.gui.widgets.analysis.shpb.pages.base_page.BaseSHPBPage`
which is the SHPB wizard's intermediate base. The Phase 0 plan called
for splitting this into pure + state-aware halves; inspection
showed the existing class is already the state-aware piece SHPB and
calibration need (no separate split is meaningful). The
:class:`~dynamat.gui.widgets.analysis.shared.WizardPage` foundation
authored in Phase 0 is the future replacement; pages migrate
pathway-by-pathway in Phases 5 and 6.

Ontology Terms
--------------
- ``dyn:`` — ``DYN_NS`` constant exposed for graph construction
- ``rdf:type`` — added by :meth:`_build_graph_from_form_data` to
  object-property targets so SHACL ``sh:class`` constraints resolve

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` — supplies graph helpers
- :mod:`dynamat.gui.widgets.base.plotting` — supplies
  :func:`create_plot_widget`
- :mod:`dynamat.gui.widgets.validation_results_dialog` — opens at
  validation time when violations or warnings are present
- :mod:`dynamat.gui.widgets.analysis.shared.wizard_page` — Phase 0
  successor primitive (REQUIRES/PROVIDES + SHACL gate)
"""

import logging
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QSplitter,
    QVBoxLayout,
    QWizardPage,
)

from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF

from ...parsers import rdf_core
from ..plotting import create_plot_widget

if TYPE_CHECKING:
    from ...core.form_validator import SHACLValidator
    from ...ontology import OntologyManager
    from ...ontology.qudt import QUDTManager
    from ...parsers import InstanceWriter

DYN_NS = "https://dynamat.utep.edu/ontology#"


class BaseWizardPage(QWizardPage):
    """
    Domain-agnostic base class for wizard pages.

    Subclasses provide page-specific UI in :meth:`_setup_ui`, optionally
    override :meth:`initializePage` / :meth:`validatePage` /
    :meth:`cleanupPage` for lifecycle hooks, and may override the
    smaller :meth:`_clear_display` / :meth:`_on_page_ready` hooks called
    by the default :meth:`initializePage` template.

    Parameters
    ----------
    state : object
        Wizard-shared state. Type varies per pathway (SHPB analysis,
        calibration); duck-typed access via attribute names.
    ontology_manager : OntologyManager
        Active ontology manager; consumed for class metadata, SPARQL,
        and unit conversion.
    qudt_manager : QUDTManager or None, optional
        Forwarded to plotting and unit-aware widgets. When ``None``,
        plotting falls back to ontology-only resolution.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    state : object
        The state object passed at construction.
    ontology_manager : OntologyManager
        Active ontology manager.
    qudt_manager : QUDTManager or None
        Active QUDT manager (or ``None``).
    logger : logging.Logger
        Per-class logger named after the subclass.
    processing_started : pyqtSignal
        Emitted by subclasses around long-running work.
    processing_finished : pyqtSignal[bool]
        Emitted with success flag after long-running work.
    status_message : pyqtSignal[str]
        Mirrors :meth:`set_status` calls for downstream listeners.

    See Also
    --------
    dynamat.gui.widgets.analysis.shared.WizardPage : Phase 0 successor
        with REQUIRES/PROVIDES slot dependencies.

    Notes
    -----
    The ``_state_form_field`` class attribute hooks form data save /
    restore: subclasses set it to the state attribute name where their
    form data lives, e.g. ``_state_form_field = "segmentation_form_data"``.
    """

    processing_started = pyqtSignal()
    processing_finished = pyqtSignal(bool)
    status_message = pyqtSignal(str)

    def __init__(
        self,
        state,
        ontology_manager: "OntologyManager",
        qudt_manager: "QUDTManager | None" = None,
        parent=None,
    ):
        super().__init__(parent)

        self.state = state
        self.ontology_manager = ontology_manager
        self.qudt_manager = qudt_manager
        self.logger = logging.getLogger(self.__class__.__name__)

        self._main_layout: QVBoxLayout | None = None
        self._progress_bar: QProgressBar | None = None
        self._status_label: QLabel | None = None

        self._initialized = False

    def _create_base_layout(self) -> QVBoxLayout:
        """Create the base page layout with status area.

        Returns:
            Main vertical layout for page content
        """
        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(10, 10, 10, 10)
        self._main_layout.setSpacing(10)

        return self._main_layout

    def _add_status_area(self) -> None:
        """Add status bar area at bottom of page."""
        if self._main_layout is None:
            return

        # Create status frame
        status_frame = QFrame()
        status_frame.setFrameStyle(QFrame.Shape.StyledPanel)
        status_frame.setMaximumHeight(40)

        status_layout = QHBoxLayout(status_frame)
        status_layout.setContentsMargins(5, 2, 5, 2)

        # Status label
        self._status_label = QLabel("Ready")
        self._status_label.setStyleSheet("color: gray;")
        status_layout.addWidget(self._status_label)

        status_layout.addStretch()

        # Progress bar (hidden by default)
        self._progress_bar = QProgressBar()
        self._progress_bar.setMaximumWidth(200)
        self._progress_bar.setVisible(False)
        status_layout.addWidget(self._progress_bar)

        self._main_layout.addWidget(status_frame)

    def _create_group_box(self, title: str, bold_title: bool = True) -> QGroupBox:
        """Create a styled group box.

        Args:
            title: Group box title
            bold_title: Whether to make title bold

        Returns:
            Configured QGroupBox
        """
        group = QGroupBox(title)

        if bold_title:
            font = QFont()
            font.setBold(True)
            group.setFont(font)

        return group

    def _create_section_label(self, text: str) -> QLabel:
        """Create a section header label.

        Args:
            text: Label text

        Returns:
            Configured QLabel
        """
        label = QLabel(text)
        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        label.setFont(font)
        return label

    def _create_plot(self, *, layout=None, tab_widget=None, tab_name=None,
                     label: str = "Plot"):
        """Create a plot widget with fallback.

        Use *either* ``layout`` (adds widget directly) or
        ``tab_widget``/``tab_name`` (adds as a tab).

        Returns:
            The plot widget, or None if creation failed.
        """
        try:
            plot = create_plot_widget(
                self.ontology_manager, self.qudt_manager, show_toolbar=True
            )
            if tab_widget is not None:
                tab_widget.addTab(plot, tab_name or label)
            elif layout is not None:
                layout.addWidget(plot)
            return plot
        except Exception as e:
            self.logger.warning(f"Could not create {label} plot: {e}")
            fallback = QLabel("Plot unavailable")
            if tab_widget is not None:
                tab_widget.addTab(fallback, tab_name or label)
            elif layout is not None:
                layout.addWidget(fallback)
            return None

    def _create_splitter_layout(self, sizes=None):
        """Create horizontal splitter with left params and right plot frames.

        Args:
            sizes: Splitter size list, default [350, 650].

        Returns:
            Tuple of (splitter, params_layout, plot_layout).
        """
        splitter = QSplitter(Qt.Orientation.Horizontal)

        params_frame = QFrame()
        params_layout = QVBoxLayout(params_frame)
        splitter.addWidget(params_frame)

        plot_frame = QFrame()
        plot_layout = QVBoxLayout(plot_frame)
        splitter.addWidget(plot_frame)

        splitter.setSizes(sizes or [350, 650])
        return splitter, params_layout, plot_layout

    # ==================== FORM SAVE / RESTORE ====================

    _state_form_field: str | None = None  # Override in subclass

    def _restore_params(self) -> None:
        """Restore form data from state using ``_state_form_field``."""
        if not self._state_form_field or not hasattr(self, '_form_widget'):
            return
        data = getattr(self.state, self._state_form_field, None)
        if data:
            self.form_builder.set_form_data(self._form_widget, data)

    def _save_params(self) -> None:
        """Save form data to state using ``_state_form_field``."""
        if not self._state_form_field or not hasattr(self, '_form_widget'):
            return
        setattr(
            self.state, self._state_form_field,
            self.form_builder.get_form_data(self._form_widget),
        )

    def set_status(self, message: str, is_error: bool = False) -> None:
        """Update status message.

        Args:
            message: Status text to display
            is_error: Whether this is an error message
        """
        if self._status_label:
            color = "red" if is_error else "gray"
            self._status_label.setStyleSheet(f"color: {color};")
            self._status_label.setText(message)

        self.status_message.emit(message)

        if is_error:
            self.logger.error(message)
        else:
            self.logger.info(message)

    def show_progress(self, indeterminate: bool = True, value: int = 0, maximum: int = 100) -> None:
        """Show progress bar.

        Args:
            indeterminate: Use indeterminate (bouncing) mode
            value: Current progress value
            maximum: Maximum progress value
        """
        if self._progress_bar:
            if indeterminate:
                self._progress_bar.setRange(0, 0)
            else:
                self._progress_bar.setRange(0, maximum)
                self._progress_bar.setValue(value)
            self._progress_bar.setVisible(True)

    def hide_progress(self) -> None:
        """Hide progress bar."""
        if self._progress_bar:
            self._progress_bar.setVisible(False)

    def show_error(self, title: str, message: str, details: str = None) -> None:
        """Show error message dialog.

        Args:
            title: Dialog title
            message: Error message
            details: Optional detailed information
        """
        self.set_status(message, is_error=True)

        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Icon.Critical)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)

        if details:
            msg_box.setDetailedText(details)

        msg_box.exec()

    def show_warning(self, title: str, message: str) -> None:
        """Show warning message dialog.

        Args:
            title: Dialog title
            message: Warning message
        """
        QMessageBox.warning(self, title, message)

    def confirm_action(self, title: str, message: str) -> bool:
        """Show confirmation dialog.

        Args:
            title: Dialog title
            message: Confirmation message

        Returns:
            True if user confirmed, False otherwise
        """
        reply = QMessageBox.question(
            self, title, message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        return reply == QMessageBox.StandardButton.Yes

    # ==================== INSTANCE WRITER HELPERS ====================

    DYN_NS = DYN_NS  # re-export as class attribute for self.DYN_NS access

    @property
    def _instance_writer(self) -> "InstanceWriter":
        """Lazy-loaded InstanceWriter for building validation graphs."""
        if not hasattr(self, '_writer_cache'):
            from ...parsers import InstanceWriter
            self._writer_cache = InstanceWriter(self.ontology_manager)
        return self._writer_cache

    def _get_range_class(self, class_uri: str, property_local_name: str) -> str | None:
        """Get rdfs:range class URI for an object property from cached metadata.

        Args:
            class_uri: Full URI of the OWL class (e.g. "https://dynamat.utep.edu/ontology#SHPBCompression")
            property_local_name: Local name of the property (e.g. "hasStrikerBar")

        Returns:
            Full range class URI, or None if not found.
        """
        if not hasattr(self, '_metadata_cache'):
            self._metadata_cache: dict[str, Any] = {}
        if class_uri not in self._metadata_cache:
            self._metadata_cache[class_uri] = self.ontology_manager.get_class_metadata_for_form(class_uri)
        metadata = self._metadata_cache[class_uri]
        for prop in metadata.properties:
            if prop.name == property_local_name and prop.range_class:
                return prop.range_class
        return None

    def _build_graph_from_form_data(
        self,
        form_data: dict[str, Any],
        class_uri: str,
        instance_id: str,
        exclude_properties: set[str] | None = None,
        extra_triples: list[tuple] | None = None,
        skip_range_types: set[str] | None = None,
    ) -> Graph:
        """Build an RDF graph from form data using InstanceWriter.

        This delegates type conversion, URI resolution, and unit conversion
        to InstanceWriter.create_single_instance(), then post-processes
        object property targets to add rdf:type triples needed by SHACL.

        Args:
            form_data: Property URI -> value dict (from FormDataHandler).
            class_uri: Full OWL class URI for the instance.
            instance_id: Instance identifier (e.g. "_val_equipment").
            exclude_properties: Set of property local names to skip.
            extra_triples: Additional (s, p, o) triples to inject.
            skip_range_types: Property local names whose object targets
                should NOT get an rdf:type triple (e.g. externally validated).

        Returns:
            Populated RDF Graph.
        """
        exclude_properties = exclude_properties or set()
        skip_range_types = skip_range_types or set()

        # Filter form data by excluded property local names
        filtered_data: dict[str, Any] = {}
        for uri, value in form_data.items():
            prop_name = uri.split("#")[-1] if "#" in uri else uri.split("/")[-1]
            if prop_name not in exclude_properties:
                filtered_data[uri] = value

        # Build graph via InstanceWriter
        writer = self._instance_writer
        ns = writer.ns_manager
        graph = Graph()
        rdf_core.setup_namespaces(graph, ns)
        instance_ref = writer.create_single_instance(
            graph, filtered_data, class_uri, instance_id
        )

        # Post-process: add rdf:type for object property targets
        DYN = Namespace(self.DYN_NS)
        for uri, value in filtered_data.items():
            if value is None or value == "":
                continue
            prop_name = uri.split("#")[-1] if "#" in uri else uri.split("/")[-1]
            if prop_name in skip_range_types:
                continue

            # Check if the value was resolved to a URIRef (object property)
            rdf_value = rdf_core.convert_to_rdf_value(value, ns)
            if isinstance(rdf_value, URIRef) and rdf_value != instance_ref:
                range_class = self._get_range_class(class_uri, prop_name)
                if range_class:
                    range_ref = rdf_core.resolve_uri(range_class, ns)
                    graph.add((rdf_value, RDF.type, range_ref))

        # Add extra triples
        if extra_triples:
            for triple in extra_triples:
                graph.add(triple)

        self.logger.debug(
            f"Built graph from form data: {len(graph)} triples, "
            f"class={class_uri}, instance={instance_id}"
        )
        return graph

    # ==================== SHACL VALIDATION HELPERS ====================

    def _validate_page_data(
        self, data_graph: Graph, page_key: str | None = None
    ) -> bool:
        """Validate page data against SHACL shapes using cumulative context.

        Merges all previously stored page graphs (from ``state.page_graphs``)
        with the current page's *data_graph* to give SHACL a full view of
        cross-page references (e.g. DataSeries nodes created by the raw-data
        page can satisfy ``appliedToSeries`` constraints on the pulse-detection
        page).

        On successful validation the current page's graph is stored on state
        under *page_key* so that subsequent pages benefit from it.

        Args:
            data_graph: RDF graph containing this page's instance data.
            page_key: Optional key under which to store *data_graph* in
                ``state.page_graphs`` after a successful validation.

        Returns:
            True if navigation should proceed, False to block.
        """
        from ..validation_results_dialog import ValidationResultsDialog

        # Build cumulative graph: all stored page graphs + current page
        merged = Graph()
        for key, stored_graph in self.state.page_graphs.items():
            # Skip the current page's stale graph (will be replaced)
            if key == page_key:
                continue
            for triple in stored_graph:
                merged.add(triple)
        for triple in data_graph:
            merged.add(triple)

        validator = self._get_cached_validator()
        result = validator.validate(merged)

        if result.has_blocking_issues():
            dialog = ValidationResultsDialog(result, parent=self)
            dialog.exec()
            return False
        elif result.has_any_issues():
            dialog = ValidationResultsDialog(result, parent=self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return False

        # Validation passed (or warnings accepted) — store this page's graph
        if page_key is not None:
            self.state.page_graphs[page_key] = data_graph

        return True

    def _get_cached_validator(self) -> "SHACLValidator":
        """Get or create cached SHACL validator from wizard.

        Caches a single SHACLValidator instance on the wizard to avoid
        reloading shapes on every page transition.

        Returns:
            SHACLValidator instance
        """
        from ...core.form_validator import SHACLValidator

        wizard = self.get_wizard()
        if wizard is not None:
            if not hasattr(wizard, '_shacl_validator') or wizard._shacl_validator is None:
                wizard._shacl_validator = SHACLValidator(self.ontology_manager)
            return wizard._shacl_validator

        # Fallback if no wizard (e.g., testing)
        return SHACLValidator(self.ontology_manager)

    # ==================== WIZARD PAGE OVERRIDES ====================

    def initializePage(self) -> None:
        """Template method for page initialization.

        Calls hooks in order: ``_clear_display`` → ``_restore_params``
        → ``_on_page_ready``.  Simple pages just override the hooks;
        complex pages (detection, export) may override this method
        entirely and call ``super().initializePage()`` first.
        """
        self.logger.debug(f"Initializing page: {self.__class__.__name__}")

        if not self._initialized:
            self._setup_ui()
            self._initialized = True

        self.hide_progress()
        self.set_status("Ready")
        self._clear_display()
        self._restore_params()
        self._on_page_ready()

    # -------- lifecycle hooks (override in subclasses) --------

    def _clear_display(self) -> None:
        """Reset display widgets to their default state."""

    def _on_page_ready(self) -> None:
        """Called after params are restored; update plots / results."""

    def validatePage(self) -> bool:
        """Called when user clicks Next or Finish.

        Override in subclasses to validate before allowing navigation.
        Return True to allow navigation, False to stay on current page.

        Returns:
            True if validation passes
        """
        return True

    def cleanupPage(self) -> None:
        """Called when user clicks Back.

        Override in subclasses to clean up page state if needed.
        """
        self.logger.debug(f"Cleaning up page: {self.__class__.__name__}")

    def _setup_ui(self) -> None:
        """Setup page UI - override in subclasses.

        This is called once when the page is first shown.
        """
        layout = self._create_base_layout()

        placeholder = QLabel("Page not implemented")
        placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(placeholder)

        self._add_status_area()

    # ==================== HELPER METHODS FOR SUBCLASSES ====================

    def get_wizard(self):
        """Get parent wizard instance.

        Returns:
            Parent wizard or None
        """
        return self.wizard()

    def get_main_window(self):
        """Get main window instance.

        Returns:
            MainWindow instance or None
        """
        wizard = self.get_wizard()
        if wizard and hasattr(wizard, 'main_window'):
            return wizard.main_window
        return None

    def get_current_user(self) -> str | None:
        """Get currently selected user URI.

        Returns:
            User URI or None
        """
        main_window = self.get_main_window()
        if main_window and hasattr(main_window, 'get_current_user'):
            return main_window.get_current_user()
        return None
