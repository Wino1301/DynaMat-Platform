"""
Top-level :class:`QMainWindow` for the DynaMat desktop application.

Role
----
Hosts the ribbon bar, activity selector, left-side action panel /
terminal split, and the central activity content frame. Each activity
(specimen form, individual manager, SHPB wizard, calibration wizard,
visualisation placeholder) is constructed lazily and cached by id so
re-selecting an activity preserves in-progress state. The window owns
the singleton :class:`OntologyManager` and forwards it to every
activity widget.

Ontology Terms
--------------
- ``dyn:Specimen`` — target class for the new-instance shortcut wired
  to the action panel

Related Modules
---------------
- :mod:`dynamat.gui.app` — instantiates this window inside the
  Qt event loop
- :mod:`dynamat.gui.widgets.forms.specimen_form` — specimen activity
- :mod:`dynamat.gui.widgets.forms.individual_manager` — individual
  manager activity
- :mod:`dynamat.gui.widgets.analysis.shpb` — SHPB wizard activity
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration` —
  JC-PINN calibration wizard activity (lazy import to avoid loading
  PyTorch on startup)
"""

import logging
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QFont
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ..ontology import OntologyManager
from .widgets.action_panel import ActionPanelWidget
from .widgets.analysis.shpb import SHPBAnalysisWizard
from .widgets.forms.individual_manager import IndividualManagerWidget
from .widgets.forms.specimen_form import SpecimenFormWidget
from .widgets.lattice import LatticeDesignFormWidget, ManufacturingFormWidget
from .widgets.terminal_widget import TerminalWidget

logger = logging.getLogger(__name__)

# Canonical URI for the new-specimen shortcut emitted by the action panel.
_DYN_NS = "https://dynamat.utep.edu/ontology#"
_SPECIMEN_CLASS_URI = f"{_DYN_NS}Specimen"


class MainWindow(QMainWindow):
    """
    Main application window for the DynaMat platform.

    Lays out a Qt main window with five elements: a menu bar, a
    ribbon toolbar with configuration / view dropdowns, an activity
    toolbar (one button per activity), a horizontal splitter dividing
    the action-panel + terminal column from the central content
    frame, and a status bar. Activities are constructed on first
    selection and cached in :attr:`activity_widgets` so reselecting an
    activity restores its state.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology singleton forwarded to every activity widget.
    parent : QWidget, optional
        Qt parent (typically ``None`` — this is the top-level window).

    Attributes
    ----------
    ontology_manager : OntologyManager
        The shared ontology singleton.
    current_activity : str or None
        The id of the activity currently displayed in the content
        frame, or ``None`` before the first activity is shown.
    activity_widgets : dict[str, QWidget]
        Cache of constructed activity widgets keyed by activity id.
    content_widget : QWidget or None
        The widget currently embedded in the central content frame,
        or ``None`` between activity switches.
    """

    status_message = pyqtSignal(str)
    activity_changed = pyqtSignal(str)

    def __init__(
        self,
        ontology_manager: OntologyManager,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)

        self.ontology_manager = ontology_manager
        self.current_activity = None
        self.activity_widgets = {}
        self.content_widget = None
        
        # Setup window
        self._setup_window()
        
        # Create interface
        self._create_menu_bar()
        self._create_ribbon_bar()
        self._create_activity_bar()
        self._create_central_widget()
        self._create_status_bar()
        
        # Connect signals
        self._connect_signals()
        
        # Initialize with specimen activity (create immediately)
        self._switch_activity("specimen")
        
        logger.info("Main window initialized")
    
    def _setup_window(self) -> None:
        """Set window title, minimum size, and starting geometry."""
        self.setWindowTitle("DynaMat Platform - Dynamic Materials Testing")
        self.setMinimumSize(1200, 800)
        self.resize(1400, 900)
        
        # Center window on screen
        self.move(100, 100)
    
    def _create_menu_bar(self) -> None:
        """Build the File / Edit / View / Help menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        new_action = QAction("&New", self)
        new_action.setShortcut("Ctrl+N")
        file_menu.addAction(new_action)
        
        open_action = QAction("&Open", self)
        open_action.setShortcut("Ctrl+O")
        file_menu.addAction(open_action)
        
        save_action = QAction("&Save", self)
        save_action.setShortcut("Ctrl+S")
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Edit menu
        edit_menu = menubar.addMenu("&Edit")
        edit_menu.addAction("&Preferences")
        
        # View menu
        view_menu = menubar.addMenu("&View")
        view_menu.addAction("&Refresh")
        view_menu.addAction("&Full Screen")
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        help_menu.addAction("&About")
        help_menu.addAction("&Documentation")
    
    def _create_ribbon_bar(self) -> None:
        """Build the ribbon toolbar with configuration / view dropdowns."""
        self.ribbon_toolbar = QToolBar("Ribbon")
        self.ribbon_toolbar.setMovable(False)
        self.ribbon_toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        
        # Configuration dropdown
        config_combo = QComboBox()
        config_combo.addItems(["Default Configuration", "SHPB Setup", "Quasi-Static Setup"])
        config_combo.setMinimumWidth(150)
        self.ribbon_toolbar.addWidget(QLabel("Configuration:"))
        self.ribbon_toolbar.addWidget(config_combo)
        
        self.ribbon_toolbar.addSeparator()
        
        # View dropdown
        view_combo = QComboBox()
        view_combo.addItems(["Standard View", "Compact View", "Expert View"])
        view_combo.setMinimumWidth(120)
        self.ribbon_toolbar.addWidget(QLabel("View:"))
        self.ribbon_toolbar.addWidget(view_combo)
        
        self.ribbon_toolbar.addSeparator()
        
        # Database connection status
        db_status = QLabel("Database: Connected")
        db_status.setStyleSheet("color: green; font-weight: bold;")
        self.ribbon_toolbar.addWidget(db_status)
        
        self.addToolBar(self.ribbon_toolbar)
    
    def _create_activity_bar(self) -> None:
        """Build the activity-selection toolbar (one button per activity)."""
        self.activity_toolbar = QToolBar("Activities")
        self.activity_toolbar.setMovable(False)
        self.activity_toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        
        # Activity action group for exclusive selection
        self.activity_group = QActionGroup(self)
        
        # Activity buttons
        activities = [
            ("specimen", "Specimen", "Manage specimen metadata and properties"),
            ("individual", "Individual Manager", "Create and manage class individuals (Users, Materials, etc.)"),
            ("lattice_designs", "Lattice Designs", "Create and manage LatticeDesign / MonolithicDesign instances"),
            ("lattice_manufacturing", "Lattice Manufacturing", "Run manufacturing pipeline for a chosen design + batch"),
            ("mechanical", "Mechanical Test", "Configure and run mechanical tests"),
            ("calibration", "Calibration", "JC-PINN constitutive model calibration"),
            ("visualize", "Visualize", "View and analyze test data")
        ]
        
        for activity_id, name, tooltip in activities:
            action = QAction(name, self)
            action.setCheckable(True)
            action.setToolTip(tooltip)
            action.setData(activity_id)
            action.triggered.connect(lambda checked, aid=activity_id: self._switch_activity(aid))
            
            self.activity_group.addAction(action)
            self.activity_toolbar.addAction(action)
            
            if activity_id == "specimen":
                action.setChecked(True)
        
        self.addToolBar(self.activity_toolbar)
    
    def _create_central_widget(self) -> None:
        """Build the central widget: left panel + content frame splitter."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main horizontal layout
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        # Create horizontal splitter
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Left panel (20% width)
        self._create_left_panel()
        
        # Main content area (80% width)
        self._create_main_content()
        
        # Set splitter proportions
        self.main_splitter.setSizes([250, 1000])  # Approximately 20% / 80%
        self.main_splitter.setChildrenCollapsible(False)
        
        main_layout.addWidget(self.main_splitter)
    
    def _create_left_panel(self) -> None:
        """Build the left column: action panel above, terminal below."""
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(5, 5, 5, 5)
        
        # Create vertical splitter for action panel and terminal
        left_splitter = QSplitter(Qt.Orientation.Vertical)
        
        # Action panel (top part of left panel)
        self.action_panel = ActionPanelWidget(self.ontology_manager)
        left_splitter.addWidget(self.action_panel)
        
        # Terminal widget (bottom part of left panel)
        self.terminal = TerminalWidget()
        left_splitter.addWidget(self.terminal)
        
        # Set splitter proportions (60% actions, 40% terminal)
        left_splitter.setSizes([300, 200])
        
        left_layout.addWidget(left_splitter)
        self.main_splitter.addWidget(left_panel)
    
    def _create_main_content(self) -> None:
        """Build the central content frame (title label + activity slot)."""
        self.content_frame = QFrame()
        self.content_frame.setFrameStyle(QFrame.Shape.StyledPanel)
        self.content_layout = QVBoxLayout(self.content_frame)
        self.content_layout.setContentsMargins(10, 10, 10, 10)
        
        # Title label
        self.content_title = QLabel("Specimen Management")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        self.content_title.setFont(title_font)
        self.content_layout.addWidget(self.content_title)
        
        # Content widget placeholder (will be replaced based on activity)
        self.content_widget = QWidget()
        self.content_layout.addWidget(self.content_widget)
        
        self.main_splitter.addWidget(self.content_frame)
    
    def _create_status_bar(self) -> None:
        """Build the bottom status bar with the activity indicator."""
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Ready")
        
        # Add permanent widgets
        self.activity_status = QLabel("Activity: Specimen")
        self.status_bar.addPermanentWidget(self.activity_status)
    
    def _connect_signals(self) -> None:
        """Wire status / activity / action-panel signals to handlers."""
        self.status_message.connect(self.status_bar.showMessage)
        self.activity_changed.connect(self._update_activity_status)
        
        # Connect action panel signals
        self.action_panel.new_instance.connect(self._on_new_instance)
    
    def _initialize_specimen_activity(self) -> None:
        """
        Construct the specimen activity widget and cache it.

        Fallback path used by :meth:`_show_specimen_activity` when the
        specimen widget has not yet been cached. The eager-init path
        runs from :meth:`__init__` via the initial
        ``_switch_activity("specimen")`` call.
        """
        try:
            logger.info("Initializing specimen activity widget")
            self.activity_widgets["specimen"] = SpecimenFormWidget(self.ontology_manager, main_window=self)
            self.log_message("Specimen form widget created and cached")
        except Exception as e:
            logger.error(f"Failed to initialize specimen form: {e}", exc_info=True)
            self.log_message(f"Failed to create specimen form: {e}", "error")
            # Create error widget as fallback
            error_widget = QLabel(f"Failed to create specimen form:\n{str(e)}")
            error_widget.setStyleSheet("color: red; padding: 20px;")
            error_widget.setWordWrap(True)
            self.activity_widgets["specimen"] = error_widget
    
    def _switch_activity(self, activity_id: str):
        """Switch to a different activity with proper widget management"""
        if activity_id == self.current_activity:
            return
        
        try:
            logger.info(f"Switching from {self.current_activity} to {activity_id}")
            
            # Remove current content widget safely
            if self.content_widget:
                self.content_layout.removeWidget(self.content_widget)
                # Don't delete cached widgets, just hide them
                if not self._is_cached_widget(self.content_widget):
                    self.content_widget.deleteLater()
                else:
                    self.content_widget.hide()
                self.content_widget = None
            
            self.current_activity = activity_id
            
            # Update content based on activity
            if activity_id == "specimen":
                self._show_specimen_activity()
            elif activity_id == "individual":
                self._show_individual_activity()
            elif activity_id == "lattice_designs":
                self._show_lattice_designs_activity()
            elif activity_id == "lattice_manufacturing":
                self._show_lattice_manufacturing_activity()
            elif activity_id == "mechanical":
                self._show_mechanical_activity()
            elif activity_id == "calibration":
                self._show_calibration_activity()
            elif activity_id == "visualize":
                self._show_visualize_activity()
            
            # Emit signals
            self.activity_changed.emit(activity_id)
            self.log_message(f"Switched to {activity_id} activity")
            
        except Exception as e:
            logger.error(f"Failed to switch to {activity_id}: {e}", exc_info=True)
            self.log_message(f"Error switching to {activity_id}: {e}", "error")
    
    def _is_cached_widget(self, widget: QWidget) -> bool:
        """Check if widget is cached in activity_widgets"""
        return widget in self.activity_widgets.values()
    
    def _show_specimen_activity(self):
        """Show specimen management interface"""
        self.content_title.setText("Specimen Management")
        
        # Use cached specimen widget
        if "specimen" in self.activity_widgets:
            self.content_widget = self.activity_widgets["specimen"]
            self.content_widget.show()  # Make sure it's visible
            self.content_layout.addWidget(self.content_widget)
            logger.info("Specimen form widget restored from cache")
        else:
            # This shouldn't happen since we initialize in __init__, but handle gracefully
            logger.warning("Specimen widget not cached, creating new one")
            self._initialize_specimen_activity()
            if "specimen" in self.activity_widgets:
                self.content_widget = self.activity_widgets["specimen"]
                self.content_layout.addWidget(self.content_widget)

    def _show_individual_activity(self):
        """Show individual manager interface"""
        self.content_title.setText("Individual Manager")

        # Create or reuse individual manager widget
        if "individual" not in self.activity_widgets:
            try:
                logger.info("Creating Individual Manager widget")
                individual_manager = IndividualManagerWidget(
                    self.ontology_manager,
                    main_window=self,
                    parent=None
                )

                # Connect signals
                individual_manager.ontology_reloaded.connect(self._on_ontology_reloaded)

                self.activity_widgets["individual"] = individual_manager
                logger.info("Individual Manager widget created successfully")

            except Exception as e:
                logger.error(f"Failed to create Individual Manager widget: {e}", exc_info=True)
                error_label = QLabel(f"Error loading Individual Manager:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["individual"] = error_label

        self.content_widget = self.activity_widgets["individual"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _show_lattice_designs_activity(self):
        """Show the LatticeDesign / MonolithicDesign management widget."""
        self.content_title.setText("Lattice Designs")

        if "lattice_designs" not in self.activity_widgets:
            try:
                logger.info("Creating LatticeDesignFormWidget")
                widget = LatticeDesignFormWidget(
                    self.ontology_manager, main_window=self, parent=None,
                )
                # When a new design is saved, refresh the manufacturing
                # widget's design combo (if it exists) so the user does
                # not need to F5 it manually.
                widget.design_saved.connect(self._on_design_saved)
                self.activity_widgets["lattice_designs"] = widget
                logger.info("LatticeDesignFormWidget created successfully")
            except Exception as e:
                logger.error(
                    f"Failed to create LatticeDesignFormWidget: {e}", exc_info=True,
                )
                error_label = QLabel(f"Error loading Lattice Designs:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["lattice_designs"] = error_label

        self.content_widget = self.activity_widgets["lattice_designs"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _show_lattice_manufacturing_activity(self):
        """Show the manufacturing pipeline runner widget."""
        self.content_title.setText("Lattice Manufacturing")

        if "lattice_manufacturing" not in self.activity_widgets:
            try:
                logger.info("Creating ManufacturingFormWidget")
                widget = ManufacturingFormWidget(
                    self.ontology_manager, main_window=self, parent=None,
                )
                self.activity_widgets["lattice_manufacturing"] = widget
                logger.info("ManufacturingFormWidget created successfully")
            except Exception as e:
                logger.error(
                    f"Failed to create ManufacturingFormWidget: {e}", exc_info=True,
                )
                error_label = QLabel(f"Error loading Lattice Manufacturing:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["lattice_manufacturing"] = error_label
        else:
            # Refresh the design / batch combos on re-entry so newly-created
            # designs / batches show up without restarting the app.
            widget = self.activity_widgets["lattice_manufacturing"]
            if hasattr(widget, "_refresh_active"):
                try:
                    widget._refresh_active()
                except Exception as e:
                    logger.warning(f"Failed to refresh manufacturing widget: {e}")

        self.content_widget = self.activity_widgets["lattice_manufacturing"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _on_design_saved(self, name: str) -> None:
        """Refresh the manufacturing widget's design combo after a new design save."""
        mfg = self.activity_widgets.get("lattice_manufacturing")
        if mfg is None or not hasattr(mfg, "_refresh_active"):
            return
        try:
            mfg._refresh_active()
            logger.debug("Refreshed manufacturing widget after design save: %s", name)
        except Exception as exc:
            logger.warning("Failed to refresh manufacturing widget: %s", exc)

    def _show_mechanical_activity(self):
        """Show mechanical test interface - SHPB Analysis Wizard"""
        self.content_title.setText("Mechanical Testing - SHPB Analysis")

        # Create or reuse SHPB wizard
        if "mechanical" not in self.activity_widgets:
            try:
                logger.info("Creating SHPB Analysis Wizard")
                wizard = SHPBAnalysisWizard(
                    self.ontology_manager,
                    main_window=self,
                    parent=None
                )

                # Connect signals
                wizard.analysis_completed.connect(self._on_analysis_completed)
                wizard.analysis_cancelled.connect(self._on_analysis_cancelled)

                self.activity_widgets["mechanical"] = wizard
                logger.info("SHPB Analysis Wizard created successfully")

            except Exception as e:
                logger.error(f"Failed to create SHPB Analysis Wizard: {e}", exc_info=True)
                error_label = QLabel(f"Error loading SHPB Analysis:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["mechanical"] = error_label

        self.content_widget = self.activity_widgets["mechanical"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _on_analysis_completed(self, file_path):
        """Handle SHPB analysis completion"""
        self.log_message(f"SHPB analysis saved: {file_path}")
        self.status_bar.showMessage(f"Analysis completed: {file_path}")

    def _on_analysis_cancelled(self):
        """Handle SHPB analysis cancellation"""
        self.log_message("SHPB analysis cancelled by user")
        self.status_bar.showMessage("Analysis cancelled")

    def _show_calibration_activity(self):
        """Show JC-PINN calibration wizard"""
        self.content_title.setText("Calibration - JC-PINN")

        if "calibration" not in self.activity_widgets:
            try:
                logger.info("Creating Calibration Wizard")
                from .widgets.analysis.strength_model_calibration import CalibrationWizard
                from ..ontology.query import CalibrationBrowseQueries

                browse_queries = CalibrationBrowseQueries(self.ontology_manager)
                wizard = CalibrationWizard(
                    self.ontology_manager,
                    main_window=self,
                    parent=None,
                    query_fn=browse_queries.list_runs_for_material,
                )
                wizard.calibration_completed.connect(self._on_calibration_completed)
                wizard.calibration_cancelled.connect(self._on_calibration_cancelled)
                self.activity_widgets["calibration"] = wizard
                logger.info("Calibration Wizard created successfully")

            except Exception as e:
                logger.error(f"Failed to create Calibration Wizard: {e}", exc_info=True)
                error_label = QLabel(f"Error loading Calibration:\n{str(e)}")
                error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                error_label.setStyleSheet("color: red; font-size: 12px;")
                self.activity_widgets["calibration"] = error_label

        self.content_widget = self.activity_widgets["calibration"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)

    def _on_calibration_completed(self, file_path):
        """Handle calibration completion"""
        self.log_message(f"Calibration saved: {file_path}")
        self.status_bar.showMessage(f"Calibration completed: {file_path}")

    def _on_calibration_cancelled(self):
        """Handle calibration cancellation"""
        self.log_message("Calibration cancelled by user")
        self.status_bar.showMessage("Calibration cancelled")

    def _show_visualize_activity(self):
        """Show visualization interface"""
        self.content_title.setText("Data Visualization")
        
        # Create or reuse visualization widget
        if "visualize" not in self.activity_widgets:
            # Placeholder for visualization widget
            self.activity_widgets["visualize"] = QLabel("Data Visualization Interface\n(Coming Soon)")
            self.activity_widgets["visualize"].setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.activity_widgets["visualize"].setStyleSheet("font-size: 16px; color: gray;")
        
        self.content_widget = self.activity_widgets["visualize"]
        self.content_widget.show()
        self.content_layout.addWidget(self.content_widget)
    
    def _update_activity_status(self, activity_id: str) -> None:
        """Update the activity indicator in the status bar."""
        activity_names = {
            "specimen": "Specimen",
            "individual": "Individual Manager",
            "mechanical": "Mechanical Test",
            "calibration": "Calibration",
            "visualize": "Visualize",
        }
        name = activity_names.get(activity_id, activity_id.title())
        self.activity_status.setText(f"Activity: {name}")

    def get_current_user(self) -> Optional[str]:
        """
        Return the currently selected user URI from the action panel.

        Used by activity widgets that stamp ``dyn:hasCreatedBy`` /
        ``dyn:hasModifiedBy`` provenance on save.

        Returns
        -------
        str or None
            User URI string, or ``None`` if no user is selected.
        """
        if self.action_panel:
            return self.action_panel.get_selected_user()
        return None

    def _on_new_instance(self, class_uri: str) -> None:
        """Route a new-instance request from the action panel."""
        if class_uri == _SPECIMEN_CLASS_URI:
            if self.current_activity != "specimen":
                self._switch_activity("specimen")

            if "specimen" in self.activity_widgets:
                specimen_widget = self.activity_widgets["specimen"]
                if hasattr(specimen_widget, 'create_new_specimen'):
                    specimen_widget.create_new_specimen()
        else:
            logger.warning(f"Cannot create instance of {class_uri} in current interface")

    def _on_ontology_reloaded(self) -> None:
        """Refresh dependent forms after the ontology graph is reloaded."""
        logger.info("Ontology reloaded - refreshing forms")

        # Refresh specimen form if it exists (to update dropdowns with new individuals)
        if "specimen" in self.activity_widgets:
            specimen_widget = self.activity_widgets["specimen"]
            # The form will automatically show new individuals on next use
            # since form dropdowns query the ontology directly
            logger.debug("Specimen widget will show new individuals on next interaction")

        self.log_message("New individuals are now available in forms")

    def log_message(self, message: str, level: str = "info") -> None:
        """Log a message to both the Python logger and the terminal widget."""
        # Log to Python logger
        if level == "error":
            logger.error(message)
        elif level == "warning":
            logger.warning(message)
        else:
            logger.info(message)
        
        # Log to terminal widget
        if hasattr(self, 'terminal'):
            self.terminal.add_message(message, level)
    
    def closeEvent(self, event) -> None:
        """Hide cached activity widgets and accept the close event."""
        try:
            # Clean up cached widgets properly
            for activity_id, widget in self.activity_widgets.items():
                if widget and not widget.isHidden():
                    widget.hide()
            
            # Accept the close event
            event.accept()
            logger.info("Main window closed")
            
        except Exception as e:
            logger.error(f"Error during window close: {e}")
            event.accept()  # Close anyway