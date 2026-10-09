"""
Ontology-driven specimen form — primary "New / Edit Specimen" surface.

Role
----
The application's main specimen editing widget. Composes
:class:`OntologyFormBuilder` to render every property of
``dyn:Specimen`` as a labelled, grouped, validated form; routes saves
through :class:`InstanceWriter` (with QUDT unit conversion and
write-time SHACL validation); routes "Load Existing" through
:class:`EntitySelectorDialog` against an
:class:`InstanceQueryBuilder` index of every TTL under
``Config.SPECIMENS_DIR``. Stamps creation / modification metadata
(``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` /
``dyn:hasModifiedBy`` / ``dyn:hasModifiedDate`` /
``dyn:hasAppVersion``) on every save, preserving original creation
provenance when editing.

Output goes to
``user_data/specimens/<SpecimenID>/<SpecimenID>_specimen.ttl`` with
sibling ``raw/`` and ``processed/`` subdirectories created only after
validation passes.

Ontology Terms
--------------
- ``dyn:Specimen`` — target class
- ``dyn:hasSpecimenID`` — primary identifier; drives output path
- ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` / ``dyn:hasModifiedBy``
  / ``dyn:hasModifiedDate`` / ``dyn:hasAppVersion`` — provenance
  metadata stamped on save
- ``rdfs:label`` — display label for selector cells
- ``gui:hasSelectorRole`` — drives the "Load Existing" dialog's
  column / filter / detail split

Related Modules
---------------
- :mod:`dynamat.gui.builders.ontology_form_builder` — supplies
  :class:`OntologyFormBuilder`
- :mod:`dynamat.gui.parsers.instance_writer` — supplies
  :class:`InstanceWriter`
- :mod:`dynamat.gui.widgets.base.entity_selector` — supplies the
  modal picker for "Load Existing"
- :mod:`dynamat.gui.widgets.validation_results_dialog` — surfaces
  SHACL outcomes
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ....config import config
from ....ontology import OntologyManager
from ....ontology.qudt import QUDTManager
from ....ontology.query import InstanceQueryBuilder, specimens_root_for_material
from ...builders import OntologyFormBuilder
from ....ontology.validation import ValidationResult
from ...parsers import InstanceWriter
from ...sync_ui import push_saved_paths, start_background_sync
from ...widgets.base.entity_selector import (
    EntitySelectorConfig,
    EntitySelectorDialog,
)
from ...widgets.validation_results_dialog import ValidationResultsDialog

logger = logging.getLogger(__name__)


class SpecimenFormWidget(QWidget):
    """
    Top-level "New / Edit Specimen" widget.

    Generates the entire form from ontology metadata via
    :class:`OntologyFormBuilder`, with toolbar actions for New / Load
    Existing / Validate / Save. Saves to the per-specimen TTL file
    under ``Config.SPECIMENS_DIR`` after running QUDT unit conversion
    and SHACL validation; the validation outcome is surfaced via
    :class:`ValidationResultsDialog`.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active ontology manager; consumed for class metadata, the form
        builder, and the instance index.
    main_window : QMainWindow or None, optional
        Parent main window. Used to read the active user via
        ``main_window.get_current_user()`` for the
        ``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy`` stamps.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    ontology_manager : OntologyManager
        The active manager.
    qudt_manager : QUDTManager or None
        Instantiated lazily; ``None`` when QUDT load fails.
    form_builder : OntologyFormBuilder
        Builder instance with dependencies pre-enabled.
    instance_writer : InstanceWriter
        Writer that performs unit conversion + SHACL validation on save.
    instance_query_builder : InstanceQueryBuilder
        SPARQL index over existing specimens; rebuilt on save.
        Resolved **lazily** on first read — the form itself never needs
        it, only the "Load Existing Specimen" selector does, and
        scanning it costs ~850 ms warm / ~3.5 s cold.  See the property.
    current_specimen_uri : str or None
        URI of the currently loaded specimen (or ``None`` for new forms).
    is_modified : bool
        Tracks unsaved changes for the "discard?" confirmation prompts.
    original_data : dict
        Snapshot of form data captured after each successful save /
        load; used to detect modifications.
    specimen_saved : pyqtSignal[dict]
        Emitted with the saved form-data dict after a successful save.
    specimen_loaded : pyqtSignal[dict]
        Emitted with the loaded data after "Load Existing".
    validation_error : pyqtSignal[str]
        Emitted with a human-readable summary when client-side
        validation fails.
    form_changed : pyqtSignal
        Reserved hook for downstream change tracking (currently
        emitted by widget factories on field updates).

    See Also
    --------
    IndividualManagerWidget : Sibling form for non-specimen catalog
        individuals.
    """
    
    # Signals
    specimen_saved = pyqtSignal(dict)
    specimen_loaded = pyqtSignal(dict)
    validation_error = pyqtSignal(str)
    form_changed = pyqtSignal()
    
    def __init__(self, ontology_manager: OntologyManager, main_window=None, parent=None):
        super().__init__(parent)

        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.logger = logging.getLogger(__name__)

        # Initialize QUDT manager for unit conversions
        try:
            self.qudt_manager = QUDTManager()
            self.qudt_manager.load()
            self.logger.info("QUDT manager initialized successfully")
        except Exception as e:
            self.logger.warning(f"Failed to initialize QUDT manager: {e}")
            self.qudt_manager = None

        # Initialize instance writer for TTL serialization
        self.instance_writer = InstanceWriter(ontology_manager)

        # Initialize form builder with dependencies
        self.form_builder = OntologyFormBuilder(ontology_manager)
        self._enable_dependencies()

        # Shared specimen index — resolved lazily by the
        # ``instance_query_builder`` property rather than here.  Nothing
        # in form construction reads it (only the "Load Existing
        # Specimen" selector does), so scanning it during __init__ put
        # seconds of disk I/O on the startup path for data the user may
        # never ask for.  MainWindow kicks off a background prefetch at
        # construction, so by the time the selector opens the scan has
        # normally already landed.
        if not config.SPECIMENS_DIR.exists():
            self.logger.warning("Specimens directory not found, creating it")
            config.SPECIMENS_DIR.mkdir(parents=True, exist_ok=True)
        self._instance_query_builder = None

        # Form state
        self.current_specimen_uri = None
        self.form_widget = None
        self.is_modified = False
        self.original_data = {}

        self._setup_ui()
        self._create_specimen_form()

        self.logger.info("Specimen form widget initialized")

    @property
    def instance_query_builder(self) -> InstanceQueryBuilder:
        """
        Shared specimen index, resolved on first read.

        Sourced from the :class:`OntologyManager` registry so every
        activity (this form, the SHPB wizard's specimen-selection page,
        etc.) consumes the same builder.  The registry re-scans on read
        whenever a writer has bumped ``om.disk_reload_count``, so the
        value is always current without an explicit refresh here.

        Reading this blocks until the index is complete — including
        waiting out a background prefetch still in flight.  That wait is
        normally zero because :class:`MainWindow` starts the prefetch at
        construction, long before a user can open the selector.

        Falls back to an empty :class:`InstanceQueryBuilder` if the scan
        fails, matching the previous constructor behaviour: the selector
        opens empty rather than the whole form failing to build.
        """
        if self._instance_query_builder is None:
            try:
                self._instance_query_builder = self.ontology_manager.get_instance_index(
                    config.specimen_roots(),
                    "https://dynamat.utep.edu/ontology#Specimen",
                    "*_specimen.ttl",
                )
            except Exception as e:
                self.logger.warning(f"Could not build specimen index: {e}")
                self._instance_query_builder = InstanceQueryBuilder(self.ontology_manager)
        return self._instance_query_builder

    def _invalidate_instance_index(self) -> None:
        """
        Drop the cached index reference so the next read re-resolves.

        Paired with ``om.bump_disk_reload_count()`` after a save or
        delete.  Deliberately does *not* re-scan here: the registry
        re-scans on the next :attr:`instance_query_builder` read, which
        defers seconds of disk I/O out of the save path and into the
        next time the user actually opens the selector.
        """
        self._instance_query_builder = None

    def _setup_ui(self):
        """Setup the widget UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Create toolbar
        self._create_toolbar(layout)
        
        # Create main content area
        self.content_frame = QFrame()
        self.content_layout = QVBoxLayout(self.content_frame)
        self.content_layout.setContentsMargins(5, 5, 5, 5)
        layout.addWidget(self.content_frame)
        
        # Create status bar
        self._create_status_bar(layout)
    
    def _create_toolbar(self, parent_layout):
        """Create toolbar with common actions"""
        toolbar = QToolBar()
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        
        # New action
        new_action = QAction("New", self)
        new_action.setShortcut("Ctrl+N")
        new_action.triggered.connect(self.new_specimen)
        toolbar.addAction(new_action)
        
        toolbar.addSeparator()

        # Load existing specimen action
        load_existing_action = QAction("Load Existing", self)
        load_existing_action.setShortcut("Ctrl+O")
        load_existing_action.triggered.connect(self.load_existing_specimen)
        toolbar.addAction(load_existing_action)

        toolbar.addSeparator()

        # Validate action
        validate_action = QAction("Validate", self)
        validate_action.setShortcut("Ctrl+Shift+V")
        validate_action.triggered.connect(self.validate_form)
        toolbar.addAction(validate_action)
        
        # Save action
        save_action = QAction("Save", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_specimen)
        toolbar.addAction(save_action)

        toolbar.addSeparator()

        # Delete action — removes the whole specimen folder. Enabled
        # only when a saved specimen is loaded (a fresh form has nothing
        # on disk to delete); mirrors IndividualManager's delete_action
        # visibility discipline.
        self.delete_action = QAction("Delete", self)
        self.delete_action.triggered.connect(self.delete_specimen)
        self.delete_action.setEnabled(False)
        toolbar.addAction(self.delete_action)

        # The "Add FEA Model" action lived here through 2026-05-26.
        # FEA-model authoring moved to the dedicated Model Designer
        # activity (Specimen FEA Model tab); the specimen form keeps
        # the read-only GeometryModels display group so users can see
        # the linked models without leaving the page.

        parent_layout.addWidget(toolbar)
    
    def _create_status_bar(self, parent_layout):
        """Create status bar"""
        self.status_bar = QFrame()
        self.status_bar.setFrameStyle(QFrame.Shape.StyledPanel)
        self.status_bar.setMaximumHeight(30)
        
        status_layout = QHBoxLayout(self.status_bar)
        status_layout.setContentsMargins(5, 2, 5, 2)
        
        # Status label
        self.status_label = QLabel("Ready")
        status_layout.addWidget(self.status_label)
        
        status_layout.addStretch()
        
        # Progress bar (initially hidden)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumWidth(200)
        status_layout.addWidget(self.progress_bar)
        
        parent_layout.addWidget(self.status_bar)
    
    def _enable_dependencies(self):
        """Enable dependency management with fallback"""
        try:
            # Try to find dependencies configuration
            config_path = Path(__file__).parent.parent.parent / "dependencies.json"
            if config_path.exists():
                self.form_builder.enable_dependencies(str(config_path))
                self.logger.info("Dependencies enabled with configuration")
            else:
                self.form_builder.enable_dependencies()
                self.logger.info("Dependencies enabled with default configuration")
        except Exception as e:
            self.logger.warning(f"Could not enable dependencies: {e}")
    
    def _create_specimen_form(self):
        """Create the specimen form using the new builder"""
        try:
            self.status_label.setText("Creating form...")
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)  # Indeterminate
            
            # Debug: Check ontology manager
            if not self.ontology_manager:
                raise RuntimeError("Ontology manager is not initialized")
            
            # Debug: Check if we can get class metadata
            specimen_uri = "https://dynamat.utep.edu/ontology#Specimen"
            try:
                class_metadata = self.ontology_manager.get_class_metadata_for_form(specimen_uri)
                self.logger.info(f"Found {len(class_metadata.properties)} properties for specimen")
                self.logger.info(f"Form groups: {list(class_metadata.form_groups.keys())}")
            except Exception as e:
                self.logger.error(f"Failed to get class metadata: {e}")
                raise RuntimeError(f"Cannot load specimen metadata: {e}")
            
            # Create form using the builder
            self.form_widget = self.form_builder.build_form(specimen_uri, self.content_frame)
            
            if not self.form_widget:
                raise RuntimeError("Form builder returned None")
            
            # Clear existing content and add new form
            self._clear_content_layout()
            self.content_layout.addWidget(self.form_widget)
            
            # build_form validated the form-widget contract
            # (FORM_WIDGET_CONTRACT), so form_fields is always present.
            field_count = len(self.form_widget.form_fields)
            self.logger.info(f"Form created successfully with {field_count} fields")

            # Log field details for debugging
            for field_uri, field in self.form_widget.form_fields.items():
                self.logger.debug(f"  Field: {field.property_metadata.display_name} (Group: {field.group_name})")

            self.status_label.setText(f"Specimen form loaded with {field_count} fields")
            
            # Store original empty data
            try:
                self.original_data = self.form_builder.get_form_data(self.form_widget)
            except Exception as e:
                self.logger.warning(f"Could not get initial form data: {e}")
                self.original_data = {}
            
            self.status_label.setText("Form created successfully")
            self.progress_bar.setVisible(False)
            
            self.logger.info("Specimen form created successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to create specimen form: {e}", exc_info=True)
            self._show_error_form(f"Failed to create form: {str(e)}")
            self.status_label.setText("Error creating form")
            self.progress_bar.setVisible(False)
    
    def _clear_content_layout(self):
        """Clear all widgets from content layout"""
        while self.content_layout.count():
            child = self.content_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
    
    def _show_error_form(self, error_message: str):
        """Show error message in place of form"""
        error_label = QLabel(f"Error: {error_message}")
        error_label.setStyleSheet("color: red; padding: 20px; background-color: #2a1a1a; border: 1px solid red;")
        error_label.setWordWrap(True)
        error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._clear_content_layout()
        self.content_layout.addWidget(error_label)

    def _extract_specimen_id(self, form_data: Dict[str, Any]) -> Optional[str]:
        """
        Extract specimen ID from form data, trying multiple possible key formats.

        Args:
            form_data: Dictionary of form data

        Returns:
            Specimen ID string, or None if not found
        """
        # Try different possible key formats
        possible_keys = [
            "https://dynamat.utep.edu/ontology#hasSpecimenID",
            "dyn:hasSpecimenID",
            "hasSpecimenID"
        ]

        for key in possible_keys:
            if key in form_data and form_data[key]:
                return str(form_data[key]).strip()

        # If not found with exact match, try searching for keys that contain "SpecimenID"
        for key in form_data.keys():
            if "SpecimenID" in key or "specimenid" in key.lower():
                value = form_data[key]
                if value:
                    self.logger.info(f"Found specimen ID with key: {key}")
                    return str(value).strip()

        self.logger.warning("Specimen ID not found in form data")
        return None

    def _extract_material_uri(self, form_data: Dict[str, Any]) -> Optional[str]:
        """Return the ``dyn:hasMaterial`` individual URI from form data, or ``None``."""
        for key in (
            "https://dynamat.utep.edu/ontology#hasMaterial",
            "dyn:hasMaterial",
        ):
            value = form_data.get(key)
            if value:
                return str(value)
        return None

    def _compute_specimen_output_path(self, form_data: Dict[str, Any]) -> Optional[Path]:
        """
        Compute output file path for specimen TTL file (without creating directories).

        NOTE: This method does NOT create any directories. Folders are created only
        after validation passes to avoid leaving empty directories when validation fails.

        Path structure: specimens/SPN-{MaterialID}-{XXX}/SPN-{MaterialID}-{XXX}_specimen.ttl

        The specimens root is routed by the selected material's
        ``dyn:isExportControlled`` flag: flagged materials land under
        ``Config.RESTRICTED_SPECIMENS_DIR`` (local-only, never synced),
        everything else under ``Config.SPECIMENS_DIR``. For a specimen
        that already exists on disk, the existing folder wins so an
        edit never silently duplicates the bundle into the other root.

        Args:
            form_data: Dictionary of form data

        Returns:
            Path object for the output file, or None if specimen ID is missing
        """
        # Extract specimen ID from form data
        specimen_id = self._extract_specimen_id(form_data)

        if not specimen_id:
            self.logger.error("Cannot generate output path: Specimen ID is missing from form data")
            return None

        # Clean specimen ID (replace spaces and special characters)
        clean_id = specimen_id.replace(" ", "-").replace("_", "-")

        # Existing bundle wins: an edit re-saves where the specimen
        # already lives.  New specimens route by the material flag.
        existing = config.resolve_specimen_dir(clean_id)
        if existing.exists():
            specimen_folder = existing
        else:
            material_uri = self._extract_material_uri(form_data)
            specimens_root = specimens_root_for_material(
                self.ontology_manager, material_uri
            )
            specimen_folder = specimens_root / clean_id

        # Compute output file path
        # user_data/specimens/SPN-{MaterialID}-{XXX}/SPN-{MaterialID}-{XXX}_specimen.ttl
        output_file = specimen_folder / f"{clean_id}_specimen.ttl"

        self.logger.info(f"Computed output path: {output_file}")
        return output_file

    def _show_validation_results(self, validation_result: ValidationResult, allow_save: bool = True) -> int:
        """
        Show validation results dialog to user.

        Args:
            validation_result: Validation result from SHACL validation
            allow_save: Whether to show "Save Anyway" button (only if no violations)

        Returns:
            Dialog result code (QMessageBox.StandardButton.Ok if user accepted)
        """
        try:
            # Create and show validation results dialog
            dialog = ValidationResultsDialog(validation_result, parent=self)
            result = dialog.exec()

            self.logger.info(f"Validation dialog closed with result: {result}")
            return result

        except Exception as e:
            self.logger.error(f"Failed to show validation results dialog: {e}", exc_info=True)
            # Fallback to simple message box
            QMessageBox.warning(
                self, "Validation Issues",
                f"Validation issues detected:\n\n{validation_result.get_summary()}"
            )
            return QMessageBox.StandardButton.Ok

    # ============================================================================
    # PUBLIC METHODS
    # ============================================================================
    
    def new_specimen(self):
        """Create new specimen form"""
        if self.is_modified:
            reply = QMessageBox.question(
                self, "Unsaved Changes",
                "You have unsaved changes. Continue without saving?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        try:
            self.form_builder.clear_form(self.form_widget)
            # Release the load-time read-only lock; ontology-pinned
            # read-only fields (gui:isReadOnly true, e.g. dyn:hasModel)
            # keep their lock via _set_group_read_only.
            self._set_group_read_only(self._LOCKED_GROUPS_ON_LOAD, False)
            # New specimen: the ID sequence is user-editable (override the
            # suggested next number to match the lab book).
            self._lock_specimen_id(False)
            self.current_specimen_uri = None
            self.is_modified = False
            self.original_data = self.form_builder.get_form_data(self.form_widget)
            self.delete_action.setEnabled(False)
            self.status_label.setText("New specimen form")
            self.logger.info("New specimen form created")

        except Exception as e:
            self.logger.error(f"Failed to create new specimen: {e}")
            QMessageBox.critical(self, "Error", f"Failed to create new specimen: {str(e)}")

    def load_existing_specimen(self):
        """Open dialog to load existing specimen using EntitySelectorDialog"""
        if self.is_modified:
            reply = QMessageBox.question(
                self, "Unsaved Changes",
                "You have unsaved changes. Continue without saving?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        try:
            # Build selector config from ontology annotations.
            ns = self.ontology_manager.namespace_manager
            selector_config = EntitySelectorConfig.from_ontology(
                class_uri=f"{ns.DYN}Specimen",
                ontology_manager=self.ontology_manager,
                show_details_panel=True,
            )

            # Use static method for convenience
            data = EntitySelectorDialog.select_entity(
                config=selector_config,
                query_builder=self.instance_query_builder,
                ontology_manager=self.ontology_manager,
                title="Load Existing Specimen",
                parent=self
            )

            if data:
                # Debug logging
                self.logger.info(f"Dialog returned {len(data)} properties")
                self.logger.debug(f"Data keys: {list(data.keys())[:10]}")  # First 10 keys

                # Load data into form
                self.logger.info("Calling load_specimen_data...")
                self.load_specimen_data(data)

                # Update current specimen URI
                self.current_specimen_uri = data.get('uri')

                # A saved specimen is now on disk → enable delete.
                self.delete_action.setEnabled(True)

                # Update status
                specimen_id = data.get(f'{ns.DYN}hasSpecimenID', 'Unknown')
                self.status_label.setText(f"Loaded specimen: {specimen_id}")
                self.logger.info(f"Loaded existing specimen: {specimen_id}")
            else:
                self.logger.debug("Dialog was cancelled or returned no data")

        except Exception as e:
            self.logger.error(f"Failed to load existing specimen: {e}", exc_info=True)
            QMessageBox.critical(
                self, "Error",
                f"Failed to load existing specimen:\n\n{str(e)}\n\n"
                f"See log for details."
            )
    
    def delete_specimen(self):
        """Permanently delete the loaded specimen's folder and all its contents.

        Removes the entire ``DYNML-{code}-{seq}/`` bundle — the specimen
        TTL, every test TTL, raw/processed data, and any FEA model
        subfolders. Guarded three ways: a loaded specimen is required,
        any calibration that trained on one of the specimen's tests
        (``prov:used``) blocks the delete and is named, and a
        confirmation dialog lists exactly what will be removed.

        Sequence numbering is intentionally untouched: the next-ID
        allocator (:meth:`GenerationEngine._get_next_specimen_sequence`)
        re-scans folders as ``max(N)+1`` on every call, so deleting the
        highest-numbered specimen frees that ID for reuse on the next add
        while deleting a mid-sequence specimen leaves a permanent gap
        (never back-filled). No counter state exists to update.
        """
        if not self.current_specimen_uri:
            return

        from ....config import config
        from ....ontology.query import calibrations_using_tests
        from ...parsers import rdf_core

        ns = self.ontology_manager.namespace_manager
        data = self.form_builder.get_form_data(self.form_widget)
        specimen_id = self._extract_specimen_id(data)
        if not specimen_id:
            specimen_id = ns.extract_local_name(self.current_specimen_uri).replace("_", "-")
        clean_id = specimen_id.replace(" ", "-").replace("_", "-")

        folder = config.resolve_specimen_dir(clean_id)
        if not folder.exists():
            QMessageBox.warning(
                self, "Not on Disk",
                f"No specimen folder found for {clean_id}. Nothing to delete.",
            )
            return

        # Enumerate contained tests + models for the confirm message and
        # the referential-integrity check.
        test_ttls = sorted(folder.glob("*_SHPBTest*.ttl"))
        model_dirs = sorted(p for p in folder.glob("*_ModelGen_*") if p.is_dir())
        test_uris = {
            f"{ns.DYN}{t.stem}" for t in test_ttls
        }

        blockers = calibrations_using_tests(self.ontology_manager, test_uris)
        if blockers:
            names = "\n".join(
                f"  • {ns.extract_local_name(b.referrer_uri)} "
                f"(uses {ns.extract_local_name(b.target_uri)})"
                for b in blockers
            )
            QMessageBox.warning(
                self, "Delete Blocked — Calibration Depends On This",
                "This specimen cannot be deleted because one or more of its "
                "tests are used by a calibration activity:\n\n"
                f"{names}\n\n"
                "Delete the dependent calibration run(s) first, then retry.",
            )
            self.status_label.setText("Delete blocked — calibration dependency")
            return

        detail = [f"Folder: {folder}"]
        if test_ttls:
            detail.append(f"{len(test_ttls)} test(s) will also be removed")
        if model_dirs:
            detail.append(f"{len(model_dirs)} FEA model bundle(s) will also be removed")

        reply = QMessageBox.question(
            self, "Confirm Delete Specimen",
            f"Permanently delete specimen {clean_id}?\n\n"
            + "\n".join(detail)
            + "\n\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            rdf_core.safe_delete_path(folder)
        except Exception as e:
            self.logger.error(f"Failed to delete specimen {clean_id}: {e}", exc_info=True)
            QMessageBox.critical(self, "Delete Failed", f"Failed to delete specimen:\n\n{e}")
            return

        self.logger.info(f"Deleted specimen folder: {folder}")

        # Clear modified flag so the clear-form step doesn't prompt about
        # unsaved changes for a specimen that no longer exists.
        self.is_modified = False

        # Refresh the shared index so the selector and every sibling
        # widget drop the now-gone specimen on next read.  The bump marks
        # every registry entry stale; dropping our reference makes the
        # next property read re-resolve.  The re-scan itself is deferred
        # to that read rather than paid here, in the delete handler.
        self.ontology_manager.bump_disk_reload_count()
        self._invalidate_instance_index()

        self.new_specimen()
        self.status_label.setText(f"Deleted specimen {clean_id}")
        QMessageBox.information(
            self, "Deleted", f"Specimen {clean_id} was permanently deleted.",
        )

    def validate_form(self):
        """Validate current form data"""
        try:
            errors = self.form_builder.validate_form(self.form_widget)
            
            if not errors:
                QMessageBox.information(self, "Validation", "Form validation passed!")
                self.status_label.setText("Validation passed")
            else:
                error_msg = "Validation errors found:\n\n"
                for field_uri, field_errors in errors.items():
                    error_msg += f"• {field_uri}: {', '.join(field_errors)}\n"
                
                QMessageBox.warning(self, "Validation Errors", error_msg)
                self.validation_error.emit(error_msg)
                self.status_label.setText("Validation failed")
            
        except Exception as e:
            self.logger.error(f"Failed to validate form: {e}")
            QMessageBox.critical(self, "Error", f"Failed to validate form: {str(e)}")
    
    def save_specimen(self):
        """
        Save the form to the specimen TTL with unit conversion and SHACL validation.

        Provenance stamps follow the form mode, not the file on disk.  A
        new form (``current_specimen_uri is None``) gets fresh
        ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` / ``dyn:hasAppVersion``,
        including when it overwrites an existing ID after the user
        confirms.  An edit of a loaded specimen keeps the stored creation
        stamps and adds ``dyn:hasModifiedBy`` / ``dyn:hasModifiedDate``;
        if the stored TTL is absent or unreadable it is stamped as new.
        With no active user (``main_window.get_current_user()`` empty) the
        save is refused with a warning before anything is written.
        """
        try:
            # First validate form structure
            errors = self.form_builder.validate_form(self.form_widget)
            if errors:
                self.validate_form()  # Show errors to user
                return

            # Get form data
            data = self.form_builder.get_form_data(self.form_widget)

            # Debug: Log all form data keys to see what we're getting
            self.logger.debug("Form data keys:")
            for key in data.keys():
                self.logger.debug(f"  - {key}: {data[key]}")

            # Extract specimen ID - try multiple possible key formats
            specimen_id = self._extract_specimen_id(data)
            if not specimen_id:
                QMessageBox.critical(
                    self, "Save Error",
                    "Cannot save specimen: Specimen ID is required.\n\n"
                    "Please fill in the Specimen ID field before saving."
                )
                return

            self.logger.info(f"Extracted specimen ID: {specimen_id}")

            # Provenance needs an authoring user: every specimen carries
            # dyn:hasCreatedBy (or hasModifiedBy) and the SHACL stamp
            # shapes require them.  Block before anything is written, as
            # IndividualManagerWidget does, instead of saving a record
            # the save gate then rejects for missing stamps.
            current_user = None
            if self.main_window and hasattr(self.main_window, 'get_current_user'):
                current_user = self.main_window.get_current_user()
            if not current_user:
                QMessageBox.warning(
                    self, "No Active User",
                    "Please select an active user before saving.\n\n"
                    "Every specimen records who created it "
                    "(dyn:hasCreatedBy) and who last modified it "
                    "(dyn:hasModifiedBy).  The active user is set from the "
                    "action panel in the main window."
                )
                self.status_label.setText("Active user required")
                self.logger.warning(f"Save blocked for {specimen_id}: no active user selected")
                return

            # Capture new-vs-edit before the write sets current_specimen_uri —
            # drives both the overwrite guard and the hub ID claim below.
            was_new = self.current_specimen_uri is None

            # Compute output path (does not create folders yet)
            output_path = self._compute_specimen_output_path(data)
            if not output_path:
                QMessageBox.critical(
                    self, "Save Error",
                    "Failed to generate output file path.\n\n"
                    "Please check the specimen ID format."
                )
                return

            self.logger.info(f"Computed output path: {output_path}")

            # Overwrite guard: a NEW specimen whose chosen ID collides with
            # one already on disk would silently overwrite it.  Editing a
            # loaded specimen (current_specimen_uri set) re-saves its own
            # folder, which is expected — no warning there.
            if was_new and output_path.exists():
                reply = QMessageBox.warning(
                    self, "Specimen already exists",
                    f"A specimen with ID '{specimen_id}' already exists:\n\n"
                    f"{output_path.parent}\n\n"
                    "Saving will OVERWRITE it. Continue?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    self.status_label.setText("Save cancelled — specimen ID already exists")
                    self.logger.info(
                        f"Save cancelled: {specimen_id} exists and user declined overwrite"
                    )
                    return

            # === ADD METADATA TRACKING ===
            # Add metadata for creation/modification tracking
            from datetime import datetime
            from rdflib import Graph, Namespace, RDF

            # New-vs-edit comes from the form mode, not from the file: a
            # NEW form saved over an existing ID (overwrite confirmed
            # above) is a fresh record and must not inherit the replaced
            # record's creation stamps.  An edit whose file is absent
            # (the loaded record's ID was changed) is stamped as new too.
            is_new_record = was_new or not output_path.exists()

            # Add metadata fields
            if is_new_record:
                # New file: add creation metadata
                data['dyn:hasCreatedBy'] = current_user
                data['dyn:hasCreatedDate'] = datetime.now().isoformat()
                data['dyn:hasAppVersion'] = config.VERSION
                self.logger.info(f"Added creation metadata for new specimen (user: {current_user})")
            else:
                # Editing existing file: preserve creation metadata, add modification metadata
                try:
                    # Load existing TTL file to extract creation metadata
                    existing_graph = Graph()
                    existing_graph.parse(output_path, format='turtle')
                    DYN = Namespace("https://dynamat.utep.edu/ontology#")

                    # Find the specimen instance (there should be only one)
                    specimen_uri = None
                    for s in existing_graph.subjects(RDF.type, DYN.Specimen):
                        specimen_uri = s
                        break

                    if specimen_uri:
                        # Extract existing creation metadata
                        for prop in [DYN.hasCreatedBy, DYN.hasCreatedDate, DYN.hasAppVersion]:
                            for _, _, value in existing_graph.triples((specimen_uri, prop, None)):
                                prop_name = str(prop).replace("https://dynamat.utep.edu/ontology#", "dyn:")
                                data[prop_name] = str(value)
                                self.logger.debug(f"Preserved creation metadata: {prop_name} = {value}")

                    # Add modification metadata
                    data['dyn:hasModifiedBy'] = current_user
                    data['dyn:hasModifiedDate'] = datetime.now().isoformat()
                    data['dyn:hasAppVersion'] = config.VERSION
                    self.logger.info(f"Preserved creation metadata and added modification metadata (user: {current_user})")

                except Exception as e:
                    self.logger.warning(f"Could not load existing metadata from {output_path}: {e}")
                    # Fallback: treat as new file if we can't read existing metadata
                    data['dyn:hasCreatedBy'] = current_user
                    data['dyn:hasCreatedDate'] = datetime.now().isoformat()
                    data['dyn:hasAppVersion'] = config.VERSION
                    self.logger.info(f"Fallback: Added creation metadata (could not read existing file)")

            # Drop batch-owned predicates so the specimen TTL does not
            # duplicate values that live on the linked SpecimenBatchID.
            # Consumers fall through dyn:hasSpecimenBatchID at read time
            # via merge_batch_inherited.  No-op when no batch is linked.
            from dynamat.ontology.query import strip_batch_owned_for_export
            strip_batch_owned_for_export(data)

            # Update status
            self.status_label.setText("Saving specimen with unit conversion and validation...")
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)  # Indeterminate

            # Write instance with automatic unit conversion and SHACL validation
            # Use the specimen_id directly (already cleaned by _extract_specimen_id)
            saved_path, validation_result = self.instance_writer.write_instance(
                form_data=data,
                class_uri="https://dynamat.utep.edu/ontology#Specimen",
                instance_id=specimen_id,  # Use the extracted specimen ID
                output_path=output_path
            )

            self.progress_bar.setVisible(False)

            # Handle validation results
            if saved_path is None:
                # Save was blocked by validation violations
                self._show_validation_results(validation_result, allow_save=False)
                self.status_label.setText("Save blocked by validation errors")
                return

            # Validation passed - now safe to create specimen subdirectories
            # (main folder already created by instance_writer)
            specimen_folder = Path(saved_path).parent
            try:
                (specimen_folder / "raw").mkdir(exist_ok=True)
                (specimen_folder / "processed").mkdir(exist_ok=True)
                self.logger.info(f"Created subdirectories in {specimen_folder}")
            except Exception as e:
                self.logger.warning(f"Failed to create subdirectories: {e}")
                # Non-critical error, continue with save

            # Check if there are warnings or infos (non-blocking issues)
            if validation_result.has_any_issues():
                # Show dialog, user can choose to continue or cancel
                user_choice = self._show_validation_results(validation_result, allow_save=True)
                if user_choice != QMessageBox.StandardButton.Ok:
                    # User canceled, but file was already saved
                    self.status_label.setText("Specimen saved (with warnings)")
                else:
                    self.status_label.setText("Specimen saved successfully")
            else:
                # No issues, save was completely successful
                self.status_label.setText("Specimen saved successfully")
                QMessageBox.information(
                    self, "Save Successful",
                    f"Specimen saved successfully!\n\nFile: {saved_path}\n\n"
                    f"- Unit conversions applied\n"
                    f"- SHACL validation passed"
                )

            # Update form state. Use the same hyphen → underscore
            # normalisation that rdf_core.create_instance_uri applies so
            # current_specimen_uri matches the actual TTL subject; the
            # FEA model dialog reads this URI back as the specimen
            # reference for hasModel.
            from ...parsers import rdf_core
            self.specimen_saved.emit(data)
            self.is_modified = False
            self.original_data = data.copy()
            self.current_specimen_uri = str(
                rdf_core.create_instance_uri(
                    specimen_id, self.ontology_manager.namespace_manager,
                )
            )

            self.logger.info(f"Specimen {specimen_id} saved successfully to {saved_path}")

            # Opportunistic hub claim: for a NEW specimen, try to claim its
            # ID at the hub (push its folder). The badge on the ID field
            # reflects confirmed / provisional / contested.  For an EDIT of
            # an existing specimen there is no ID to claim, but the bundle
            # still changed — push it now so the edit reaches the hub
            # without waiting for app exit (same fail-soft background path).
            if was_new:
                self._attempt_id_claim(specimen_id, Path(saved_path).parent)
            else:
                push_saved_paths(
                    self.main_window,
                    f"specimen: update {specimen_id}",
                    [Path(saved_path).parent],
                )

            # InstanceWriter.write_instance bumps om.disk_reload_count
            # on save, so the next call to om.get_instance_index(...)
            # — here and in every sibling widget — re-scans lazily.
            # Dropping our reference is enough to pick that up; the
            # re-scan happens on the next property read rather than
            # stalling the save handler.
            self._invalidate_instance_index()

        except Exception as e:
            self.logger.error(f"Failed to save specimen: {e}", exc_info=True)
            self.progress_bar.setVisible(False)
            self.status_label.setText("Save failed")
            QMessageBox.critical(
                self, "Save Error",
                f"Failed to save specimen:\n\n{str(e)}\n\n"
                f"See log for details."
            )
    
    # Groups locked read-only when a saved specimen is loaded.  The
    # underlying test / model records are owned by their respective
    # writers (SHPB wizard for tests; SpecimenFEAModelWidget for
    # FEA models in the Model Designer activity); the Specimen form
    # is a viewer for these links, never an editor.
    _LOCKED_GROUPS_ON_LOAD: tuple[str, ...] = ("TestHistory", "GeometryModels")

    def _set_group_read_only(self, group_names: tuple[str, ...], read_only: bool) -> None:
        """Toggle read-only state on every form field belonging to *group_names*.

        Mirrors :meth:`WidgetFactory._apply_common_properties`' dispatch
        so widgets that don't expose ``setReadOnly`` (combo boxes,
        QLabel surrogates) still end up effectively non-interactive.
        Permanent ontology-driven read-only fields (``gui:isReadOnly
        true``) keep their lock regardless of the *read_only* flag.
        """
        if not self.form_widget:
            return

        wanted = set(group_names)
        for field in self.form_widget.form_fields.values():
            if field.group_name not in wanted:
                continue
            widget = field.widget
            permanently_locked = getattr(
                field.property_metadata, "is_read_only", False,
            )
            effective = read_only or permanently_locked

            if isinstance(widget, QLabel):
                continue  # naturally read-only
            if hasattr(widget, "setReadOnly"):
                widget.setReadOnly(effective)
            elif isinstance(widget, QComboBox):
                widget.setEditable(False)
                widget.setFocusPolicy(
                    Qt.FocusPolicy.NoFocus if effective
                    else Qt.FocusPolicy.StrongFocus,
                )
            else:
                widget.setEnabled(not effective)

    def _lock_specimen_id(self, read_only: bool) -> None:
        """Lock or unlock the editable specimen-ID sequence field.

        The ID is a :class:`SpecimenIDWidget` (prefix label + sequence
        spin box). It is editable when creating a new specimen — so the
        user can override the auto-suggested next sequence to match the
        physical lab book — and locked when editing a saved specimen,
        whose ID is fixed (changing it would orphan its on-disk folder).
        Field-scoped rather than group-scoped: the ``Identification`` group
        holds other fields that stay editable on load.
        """
        if not self.form_widget:
            return
        for field in self.form_widget.form_fields.values():
            uri = getattr(field.property_metadata, "uri", "") or ""
            if uri.endswith("hasSpecimenID") and hasattr(field.widget, "setReadOnly"):
                field.widget.setReadOnly(read_only)
                return

    def _set_id_confirmation(self, state: str) -> None:
        """Set the hub-claim badge on the specimen-ID widget (no-op if absent)."""
        if not self.form_widget:
            return
        for field in self.form_widget.form_fields.values():
            uri = getattr(field.property_metadata, "uri", "") or ""
            if uri.endswith("hasSpecimenID") and hasattr(
                field.widget, "set_confirmation_state"
            ):
                field.widget.set_confirmation_state(state)
                return

    def _attempt_id_claim(self, specimen_id: str, specimen_folder: Path) -> None:
        """
        Claim a new specimen's ID at the hub by pushing its folder.

        Runs only when hub sync is enabled and the specimen lives inside
        the syncable tree — export-controlled specimens go to the
        restricted tree, which is never synced, so they stay local with no
        badge. The push is the atomic counter: accepted → confirmed,
        rebase-conflict on the folder → contested (the hub already holds
        the ID), unreachable → provisional (retried at the next sync).
        Non-blocking: the push runs on a worker thread and the badge
        updates via :meth:`_on_id_claimed` when it returns.
        """
        mgr = getattr(self.main_window, "sync_manager", None) if self.main_window else None
        if mgr is None:
            return  # sync off / not configured — ID stays local-only
        try:
            repo = Path(mgr.repo_dir).resolve()
            if not specimen_folder.resolve().is_relative_to(repo):
                return  # restricted / outside the synced tree
        except (OSError, ValueError):
            return

        self._pending_claim = (specimen_id, specimen_folder)
        self._set_id_confirmation("claiming")
        message = f"Add specimen {specimen_id}"
        start_background_sync(
            self,
            lambda: mgr.sync_out(message, paths=[specimen_folder]),
            self._on_id_claimed,
        )

    def _on_id_claimed(self, report) -> None:
        """Map a claim :class:`SyncReport` to the ID badge."""
        if report is not None and report.ok and report.pushed:
            self._set_id_confirmation("confirmed")
        elif report is not None and report.conflict:
            self._set_id_confirmation("contested")
            self._resolve_contested_id()
        else:
            # offline / push failed — saved locally, claim retries on next sync
            self._set_id_confirmation("provisional")

    def _next_free_specimen_id(self, material_code: str) -> str:
        """Next un-used ``DYNML-{code}-{NNNN}`` across both specimen roots."""
        pattern = re.compile(rf"^DYNML-{re.escape(material_code)}-(\d+)$", re.IGNORECASE)
        hi = 0
        for root in config.specimen_roots():
            if not root.exists():
                continue
            for child in root.iterdir():
                m = pattern.match(child.name)
                if child.is_dir() and m:
                    hi = max(hi, int(m.group(1)))
        return f"DYNML-{material_code}-{hi + 1:04d}"

    def _resolve_contested_id(self) -> None:
        """
        Offer to renumber a contested specimen to a free ID and re-claim.

        The hub already holds the just-claimed ID (a different specimen).
        Rather than dead-ending at a warning, propose the next free local
        ID, and on confirmation rename the on-disk bundle in place
        (:func:`rename_specimen` rewrites the token throughout), update the
        form's ID widget + current URI, and re-attempt the claim.
        """
        pending = getattr(self, "_pending_claim", None)
        if not pending:
            return
        contested_id, folder = pending
        m = re.match(r"^DYNML-(?P<code>.+)-\d+$", contested_id)
        if not m:
            QMessageBox.warning(
                self, "Specimen ID already taken",
                f"'{contested_id}' is already claimed at the hub. Your data is "
                "saved locally; pick a different ID and save again.",
            )
            return

        free_id = self._next_free_specimen_id(m.group("code"))
        reply = QMessageBox.question(
            self, "Specimen ID already taken",
            f"'{contested_id}' is already claimed at the hub by another "
            f"workstation.\n\nRenumber this specimen to '{free_id}' and "
            "re-claim it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            self.status_label.setText("Saved locally with a contested ID")
            return

        from ....sync.reconcile import rename_specimen, rewrite_referrers
        from ...parsers import rdf_core
        try:
            new_folder = rename_specimen(folder, contested_id, free_id)
            # Retarget any cross-bundle referrer (e.g. a calibration run
            # that prov:used one of this specimen's tests) within the
            # local tree.  Safe here: this is a renumber inside one
            # coherent data tree, so every reference unambiguously means
            # this specimen.  Usually a no-op for a freshly created one.
            referrers = rewrite_referrers(
                contested_id, free_id,
                (*config.specimen_roots(), *config.calibration_roots(),
                 *config.batches_roots()),
                skip_dir=new_folder,
            )
            if referrers:
                self.logger.info(
                    f"Retargeted {len(referrers)} referrer(s) to {free_id}"
                )
        except Exception as exc:
            self.logger.error(f"Failed to renumber {contested_id} -> {free_id}: {exc}")
            QMessageBox.critical(self, "Renumber failed", str(exc))
            return

        self._set_specimen_id_value(free_id)
        self.current_specimen_uri = str(
            rdf_core.create_instance_uri(free_id, self.ontology_manager.namespace_manager)
        )
        self.status_label.setText(f"Renumbered to {free_id} — re-claiming")
        self.logger.info(f"Renumbered contested {contested_id} -> {free_id}")
        self._attempt_id_claim(free_id, new_folder)

    def _set_specimen_id_value(self, full_id: str) -> None:
        """Push a new composed ID into the specimen-ID widget (no-op if absent)."""
        if not self.form_widget:
            return
        for field in self.form_widget.form_fields.values():
            uri = getattr(field.property_metadata, "uri", "") or ""
            if uri.endswith("hasSpecimenID") and hasattr(field.widget, "set_specimen_id"):
                field.widget.set_specimen_id(full_id)
                return

    def load_specimen_data(self, data: Dict[str, Any]):
        """Load specimen data into form"""
        try:
            self.logger.info(f"load_specimen_data: Received {len(data)} properties")

            # Log sample properties for debugging
            sample_props = list(data.keys())[:5]
            self.logger.debug(f"Sample property keys: {sample_props}")

            # Clear form first to reset all fields and visibility state
            self.logger.debug("Clearing form before loading new data")
            self.form_builder.clear_form(self.form_widget)

            # Load the data with loading mode (automatically enabled in set_form_data)
            # Loading mode suppresses generation constraints to preserve loaded values
            # Other constraints (visibility, calculation, population) run normally
            success = self.form_builder.set_form_data(self.form_widget, data)

            self.logger.info(f"form_builder.set_form_data returned: {success}")

            # Note: We don't call _evaluate_all_constraints() here because:
            # - Constraints already evaluated during loading (as each field was set)
            # - Calling it again would regenerate the specimen ID (loading mode is now off)
            # - Visibility constraints already ran during loading to show/hide appropriate fields

            if success:
                # Lock TestHistory / GeometryModels — those records are
                # owned by the SHPB wizard / SpecimenFEAModelWidget, not this form.
                self._set_group_read_only(self._LOCKED_GROUPS_ON_LOAD, True)
                # A saved specimen's ID is fixed: changing the sequence would
                # orphan its on-disk DYNML-{code}-{seq}/ folder.
                self._lock_specimen_id(True)

                self.original_data = data.copy()
                self.is_modified = False
                self.status_label.setText("Specimen data loaded")
                self.specimen_loaded.emit(data)
                self.logger.info("Specimen data successfully loaded into form")
            else:
                self.logger.warning("set_form_data returned False - some data could not be loaded")
                QMessageBox.warning(self, "Warning", "Some data could not be loaded")

        except Exception as e:
            self.logger.error(f"Failed to load specimen data: {e}", exc_info=True)
            QMessageBox.critical(self, "Error", f"Failed to load specimen data: {str(e)}")
    
    def get_form_data(self) -> Dict[str, Any]:
        """Get current form data"""
        try:
            return self.form_builder.get_form_data(self.form_widget)
        except Exception as e:
            self.logger.error(f"Failed to get form data: {e}")
            return {}
    
    def is_form_modified(self) -> bool:
        """Check if form has been modified"""
        try:
            return self.form_builder.is_form_modified(self.form_widget, self.original_data)
        except Exception as e:
            self.logger.error(f"Failed to check if form is modified: {e}")
            return False
    
    def get_form_complexity_analysis(self) -> Dict[str, Any]:
        """Get analysis of form complexity"""
        try:
            return self.form_builder.analyze_form_complexity("Specimen")
        except Exception as e:
            self.logger.error(f"Failed to analyze form complexity: {e}")
            return {}
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get widget statistics"""
        try:
            form_stats = self.form_builder.get_statistics()
            return {
                'form_builder_stats': form_stats,
                'current_specimen_uri': self.current_specimen_uri,
                'is_modified': self.is_form_modified(),
                'form_created': self.form_widget is not None
            }
        except Exception as e:
            self.logger.error(f"Failed to get statistics: {e}")
            return {}