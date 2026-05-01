"""
Wizard page 1 — pick a specimen or elastic calibration test.

Role
----
The pathway pivot. Combines an :class:`EntitySelectorWidget`-backed
specimen table with a list of previously-exported elastic
calibration tests (discovered via
:func:`discover_elastic_tests`). The user's pick determines
``state.is_elastic`` and seeds either a fresh material-test analysis
or a re-analysis of an existing elastic test (loaded via
:class:`TestTTLLoader`).

Ontology Terms
--------------
- ``dyn:Specimen`` — class targeted by the selector
- ``dyn:ElasticTest`` — sentinel test type for bar-on-bar elastic
  calibration runs (no specimen)
- ``gui:hasSelectorRole`` — drives the selector's column / filter /
  detail split

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.entity_selector` — supplies the
  embedded selector widget
- :mod:`dynamat.ontology.query` — supplies
  :class:`InstanceQueryBuilder` and
  :func:`discover_elastic_tests`
- :mod:`dynamat.gui.widgets.analysis.shpb.state.test_ttl_loader` —
  rebuilds :class:`SHPBAnalysisState` from a prior elastic test TTL
"""

import logging
from pathlib import Path
from typing import Optional, Dict, Any, List

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QVBoxLayout, QGroupBox, QMessageBox, QPushButton, QCheckBox,
)

from .base_page import BaseSHPBPage
from ....base.entity_selector import EntitySelectorConfig, EntitySelectorWidget
from ......ontology.query import InstanceQueryBuilder, discover_elastic_tests
from ......config import config
from ..state.test_ttl_loader import TestTTLLoader
from ..constants import DYN_NS

logger = logging.getLogger(__name__)

# Sentinel URI prefix for elastic test entries injected into the specimen table
_ELASTIC_URI_PREFIX = f"{DYN_NS}ELASTIC_"


class SpecimenSelectionPage(BaseSHPBPage):
    # KG-bridge slot declarations for the Phase 0 wizard composer.
    # Pathway pivot: requires nothing, provides the specimen ref + test type
    # (the test-type choice between SHPBCompression and ElasticTest).
    REQUIRES: tuple[str, ...] = ()
    PROVIDES: tuple[str, ...] = (
        "dyn:performedOn",
        "dyn:hasTestType",
    )

    """Specimen selection page for SHPB analysis.

    Uses EntitySelectorWidget for:
    - Material filter dropdown (SPARQL-based filtering)
    - Table view of available specimens
    - Selected specimen details display
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Select Specimen or Elastic Test")
        self.setSubTitle("Choose a specimen from the database, load a previous elastic test, or start a new one.")

        # Query builder for specimen lookup
        self.query_builder: Optional[InstanceQueryBuilder] = None

        # Entity selector widget
        self._entity_selector: Optional[EntitySelectorWidget] = None

        # Cached elastic test metadata from discovery
        self._elastic_tests: List[Dict[str, Any]] = []

        # Track the last specimen URI that was forwarded from this page so
        # that returning via Back always resets _loaded_from_previous.
        self._forwarded_specimen_uri: Optional[str] = None

    def _setup_ui(self) -> None:
        """Setup page UI."""
        layout = self._create_base_layout()

        # Build selector config from gui:hasSelectorRole ontology annotations
        selector_config = EntitySelectorConfig.from_ontology(
            class_uri=f"{DYN_NS}Specimen",
            ontology_manager=self.ontology_manager,
            show_details_panel=True,
            show_search_box=True,
            show_refresh_button=True,
        )

        # Create group box for selector
        selector_group = self._create_group_box("Select Specimen")
        selector_layout = QVBoxLayout(selector_group)

        # Create entity selector widget (query builder set in initializePage)
        self._entity_selector = EntitySelectorWidget(
            config=selector_config,
            ontology_manager=self.ontology_manager,
            parent=self
        )

        # Connect signals
        self._entity_selector.selection_changed.connect(self._on_selection_changed)
        self._entity_selector.entity_selected.connect(self._on_entity_selected)
        self._entity_selector.loading_started.connect(self._on_loading_started)
        self._entity_selector.loading_finished.connect(self._on_loading_finished_and_inject_elastic)
        self._entity_selector.error_occurred.connect(self._on_error)

        selector_layout.addWidget(self._entity_selector)
        layout.addWidget(selector_group)

        # Elastic-tests toggle: shown/hidden from the specimen table.
        # Auto-overridden (hidden) whenever a material filter is active,
        # since elastic tests have no specimen or material association.
        self._show_elastic_cb = QCheckBox("Show Elastic Tests in table")
        self._show_elastic_cb.setChecked(True)
        self._show_elastic_cb.setToolTip(
            "Include previously recorded elastic calibration tests alongside "
            "specimens.  Automatically hidden when a material filter is set."
        )
        self._show_elastic_cb.toggled.connect(self._on_show_elastic_toggled)
        layout.addWidget(self._show_elastic_cb)

        # Elastic calibration test button
        self._elastic_btn = QPushButton("Start Elastic Calibration Test")
        self._elastic_btn.setToolTip(
            "Start a bar-to-bar elastic test without a specimen. "
            "Used for equipment calibration and alignment verification."
        )
        self._elastic_btn.clicked.connect(self._start_elastic_test)
        layout.addWidget(self._elastic_btn)

        self._add_status_area()

    def initializePage(self) -> None:
        """Initialize page when it becomes current.

        Called by QWizard on next()/restart() — NOT on back().
        Resets all downstream state so each visit starts fresh.
        This ensures the previous-test dialog re-triggers and stale
        data from a prior run does not leak into a new analysis.
        """
        super().initializePage()

        # Reset all state so the wizard starts clean from this page
        self.state.reset_from_stage(1)
        self.state.specimen_uri = None
        self.state.specimen_id = None
        self.state.specimen_data = None
        self._forwarded_specimen_uri = None

        # Initialize query builder if needed
        if self.query_builder is None:
            self._initialize_query_builder()

        # Set query builder on entity selector (triggers refresh which
        # clears the table selection — see _populate_table).
        if self._entity_selector and self.query_builder:
            self._entity_selector.set_query_builder(self.query_builder)

            # Load filter options from ontology
            if self._entity_selector._filter_panel:
                self._entity_selector._filter_panel.load_filter_options_from_ontology()

            # Ensure no stale visual selection persists after refresh
            self._entity_selector.clear_selection()

    def cleanupPage(self) -> None:
        """Called when the user navigates away from this page via Back.

        NOT called on Next — only on Back from the *next* page.
        We use this to reset ``_loaded_from_previous`` so that
        returning to this page always re-prompts the dialog.
        """
        super().cleanupPage()

    def _reset_for_reentry(self) -> None:
        """Reset transient flags when the page becomes visible again.

        Handles the case where the user navigated forward (dialog was
        answered) and then came back — the dialog must re-appear so the
        user can reconsider their choice.
        """
        self.state._loaded_from_previous = False
        self._forwarded_specimen_uri = None

    def _start_elastic_test(self) -> None:
        """Start elastic bar-to-bar calibration test (no specimen)."""
        self.state.is_elastic = True
        self.state.specimen_uri = None
        self.state.specimen_id = None
        self.state.specimen_data = None
        self.state._loaded_from_previous = True  # Skip previous-test dialog
        self._forwarded_specimen_uri = None
        self.set_status("Elastic calibration test mode")
        self.logger.info("Starting elastic bar-to-bar calibration test")
        self.wizard().next()

    def _select_elastic_test(self, data: Dict[str, Any]) -> None:
        """Handle selection of an elastic test row in the table.

        Sets up state so validatePage knows to load the elastic test TTL.
        """
        # When switching from a specimen to an elastic test (or vice versa),
        # reset downstream state and force re-prompt.
        if not self.state.is_elastic or self.state.specimen_uri != data.get('uri'):
            self.state.reset_from_stage(2)
            self.state._loaded_from_previous = False
            self.state.page_graphs = {}

        self.state.is_elastic = True
        self.state.specimen_uri = data.get('uri')
        self.state.specimen_id = None
        self.state.specimen_data = data
        self._forwarded_specimen_uri = None
        test_id = data.get(f"{DYN_NS}hasTestID", "")
        self.set_status(f"Selected elastic test: {test_id}")

    def _offer_load_elastic_test(self) -> Optional[bool]:
        """Show dialog asking whether to load the selected elastic test.

        Returns True if loaded, False if user chose new analysis, None if
        dialog was dismissed.
        """
        data = self.state.specimen_data
        test_id = data.get(f"{DYN_NS}hasTestID", "") if data else ""

        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setWindowTitle("Previous Elastic Test Found")
        msg.setText(
            f"You selected elastic test: {test_id}\n\n"
            "Would you like to load its parameters, or start a fresh elastic test?"
        )
        load_btn = msg.addButton("Load Previous Test", QMessageBox.ButtonRole.ActionRole)
        new_btn = msg.addButton("Start New Analysis", QMessageBox.ButtonRole.ActionRole)
        msg.setWindowFlags(
            msg.windowFlags() & ~Qt.WindowType.WindowCloseButtonHint
        )
        msg.exec()

        clicked = msg.clickedButton()
        if clicked is None or clicked not in (load_btn, new_btn):
            return None

        if clicked == new_btn:
            self.state.reset_from_stage(2)
            self.state._loaded_from_previous = True
            return False

        # Load the elastic test TTL
        file_path_str = data.get('file_path') if data else None
        if not file_path_str:
            self.show_warning("Error", "Could not locate the elastic test TTL file.")
            return None

        ttl_path = Path(file_path_str)
        if not ttl_path.exists():
            self.show_warning("File Not Found", f"Test file not found: {ttl_path}")
            return None

        loader = TestTTLLoader(qudt_manager=self.qudt_manager)
        success = loader.load(ttl_path, self.state)

        if success:
            self.set_status(f"Loaded elastic test: {test_id}")
            self.logger.info(f"Loaded previous elastic test from {ttl_path}")
            return True

        self.show_warning("Load Failed", "Failed to parse the elastic test TTL.")
        return None

    def validatePage(self) -> bool:
        """Validate before allowing Next.

        If the selected specimen has a linked SHPBCompression test and the
        user hasn't already loaded it, offer to prefill the wizard state
        from the previous test TTL.
        """
        # Elastic mode: new elastic test (button) or already loaded/dismissed
        if self.state.is_elastic and self.state._loaded_from_previous:
            return True

        # Elastic mode: selected a previous elastic test from table
        if self.state.is_elastic and self.state.specimen_data:
            choice = self._offer_load_elastic_test()
            if choice is None:
                return False
            self._forwarded_specimen_uri = self.state.specimen_uri
            return True

        if not self.state.specimen_uri:
            self.show_warning("Selection Required", "Please select a specimen before continuing.")
            return False

        if not self.state.specimen_data:
            self.show_warning("Data Error", "Failed to load specimen data. Please try selecting again.")
            return False

        # If the specimen changed since the last time we advanced,
        # wipe downstream state and force re-prompt.
        if self.state.specimen_uri != self._forwarded_specimen_uri:
            self.state.reset_from_stage(2)
            self.state._loaded_from_previous = False

        # Check for existing SHPB test on this specimen
        if not self.state._loaded_from_previous:
            test_ref = self.state.specimen_data.get(f"{DYN_NS}hasSHPBCompressionTest")
            if test_ref:
                choice = self._offer_load_previous(test_ref)
                if choice is None:
                    # Dialog was dismissed without a selection — block navigation
                    return False

        # Record which specimen we forwarded with
        self._forwarded_specimen_uri = self.state.specimen_uri
        return True

    # ------------------------------------------------------------------
    # Previous-test loading
    # ------------------------------------------------------------------

    def _offer_load_previous(self, test_ref) -> Optional[bool]:
        """Show dialog asking whether to load a previous test.

        Args:
            test_ref: URI string (or list) of the linked SHPBCompression test.

        Returns:
            True if previous test was loaded, False if user chose new analysis,
            None if dialog was dismissed without a valid choice.
        """
        # Normalize to single URI string
        if isinstance(test_ref, list):
            test_ref = test_ref[0]
        test_uri = str(test_ref)

        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setWindowTitle("Previous Test Found")
        msg.setText(
            "This specimen has a previously completed SHPB test.\n\n"
            "Would you like to load the previous test parameters?"
        )
        # Use ActionRole for both buttons so Qt does not auto-assign
        # either as the escape button when the user presses Escape / X.
        load_btn = msg.addButton("Load Previous Test", QMessageBox.ButtonRole.ActionRole)
        new_btn = msg.addButton("Start New Analysis", QMessageBox.ButtonRole.ActionRole)
        # Remove the window close button so the user must click a button
        msg.setWindowFlags(
            msg.windowFlags() & ~Qt.WindowType.WindowCloseButtonHint
        )
        msg.exec()

        clicked = msg.clickedButton()

        # Safety net: if dialog was somehow dismissed without a click
        if clicked is None or clicked not in (load_btn, new_btn):
            return None

        if clicked == new_btn:
            # User explicitly chose new analysis — clear any stale downstream
            # state and mark as handled so we don't ask again.
            self.state.reset_from_stage(2)
            self.state._loaded_from_previous = True
            return False

        # User chose to load previous test
        # Discover the TTL file
        ttl_path = self._find_test_ttl(test_uri)
        if ttl_path is None:
            self.show_warning(
                "File Not Found",
                "Could not locate the test TTL file for the previous analysis."
            )
            return None

        # Load TTL into state
        loader = TestTTLLoader(qudt_manager=self.qudt_manager)
        success = loader.load(ttl_path, self.state)

        if success:
            self.set_status("Loaded previous test parameters")
            self.logger.info(f"Loaded previous test from {ttl_path}")
            return True
        else:
            self.show_warning(
                "Load Failed",
                "Failed to parse the previous test TTL. Starting with empty state."
            )
            return None

    def _find_test_ttl(self, test_uri: str) -> Optional[Path]:
        """Locate the TTL file for a test URI.

        Tries:
        1. Exact match: specimen_dir / {test_local_name}.ttl
        2. Hyphen/underscore variants
        3. Glob fallback: *SHPBTest*.ttl

        Args:
            test_uri: Full URI of the test individual.

        Returns:
            Path to TTL file, or None if not found.
        """
        if not self.state.specimen_id:
            return None

        specimen_dir = config.SPECIMENS_DIR / self.state.specimen_id

        # Also try underscore variant of specimen ID for folder name
        specimen_id_underscore = self.state.specimen_id.replace("-", "_")
        alt_specimen_dir = config.SPECIMENS_DIR / specimen_id_underscore

        for sdir in (specimen_dir, alt_specimen_dir):
            if not sdir.exists():
                continue

            # Extract local name from URI
            test_local = test_uri.split("#")[-1] if "#" in test_uri else test_uri.split("/")[-1]

            # Try exact match
            ttl_path = sdir / f"{test_local}.ttl"
            if ttl_path.exists():
                return ttl_path

            # Try hyphen/underscore variants
            for variant in (
                test_local.replace("-", "_"),
                test_local.replace("_", "-"),
            ):
                ttl_path = sdir / f"{variant}.ttl"
                if ttl_path.exists():
                    return ttl_path

            # Glob fallback
            matches = list(sdir.glob("*SHPBTest*.ttl"))
            if matches:
                return matches[0]

        return None

    def _initialize_query_builder(self) -> None:
        """Initialize the instance query builder."""
        try:
            self.query_builder = InstanceQueryBuilder(self.ontology_manager)

            # Scan specimens directory
            if config.SPECIMENS_DIR.exists():
                indexed = self.query_builder.scan_and_index(
                    config.SPECIMENS_DIR,
                    f"{DYN_NS}Specimen",
                    "*_specimen.ttl"
                )
                self.logger.info(f"Indexed {indexed} specimens")
            else:
                self.logger.warning("Specimens directory not found")

        except Exception as e:
            self.logger.error(f"Failed to initialize query builder: {e}")
            self.set_status(f"Error: {e}", is_error=True)

    def _on_selection_changed(self, data: Dict[str, Any]) -> None:
        """Handle selection change - load specimen or elastic test details."""
        if data.get('_is_elastic'):
            self._select_elastic_test(data)
        else:
            self._load_specimen_details(data)

    def _on_entity_selected(self, data: Dict[str, Any]) -> None:
        """Handle double-click selection."""
        if data.get('_is_elastic'):
            self._select_elastic_test(data)
        else:
            self._load_specimen_details(data)

    def _on_loading_started(self) -> None:
        """Handle loading started."""
        self.show_progress()

    def _on_loading_finished_and_inject_elastic(self, specimen_count: int) -> None:
        """Handle loading finished — inject elastic tests into the table.

        Elastic tests are suppressed when either (a) the user has turned
        off the "Show Elastic Tests" toggle, or (b) a material filter is
        active in the entity selector.  Elastic tests carry no specimen
        or material association, so surfacing them under a material
        filter would be misleading.
        """
        self.hide_progress()

        show_elastic = self._show_elastic_cb.isChecked()
        material_filter_active = self._has_material_filter()

        if show_elastic and not material_filter_active:
            self._elastic_tests = discover_elastic_tests(config.ELASTIC_DIR)
            if self._elastic_tests and self._entity_selector:
                self._inject_elastic_rows()
        else:
            self._elastic_tests = []

        if material_filter_active:
            elastic_msg = " (elastic tests hidden by material filter)"
        elif not show_elastic:
            elastic_msg = " (elastic tests hidden)"
        elif self._elastic_tests:
            elastic_msg = f", {len(self._elastic_tests)} elastic test(s)"
        else:
            elastic_msg = ""
        self.set_status(f"Found {specimen_count} specimen(s){elastic_msg}")

    def _has_material_filter(self) -> bool:
        """True iff the entity selector has an active hasMaterial filter."""
        if not self._entity_selector or not self._entity_selector._filter_panel:
            return False
        filters = self._entity_selector._filter_panel.get_filter_values() or {}
        return any("hasMaterial" in str(key) for key in filters)

    def _on_show_elastic_toggled(self, _checked: bool) -> None:
        """Refresh the table when the elastic-tests toggle changes."""
        if self._entity_selector:
            self._entity_selector.refresh()

    def _inject_elastic_rows(self) -> None:
        """Append elastic test entries to the entity selector table."""
        table = self._entity_selector._table
        display_props = self._entity_selector.config.get_normalized_display_properties()

        table.setSortingEnabled(False)
        existing_rows = table.rowCount()

        from PyQt6.QtWidgets import QTableWidgetItem

        for i, test in enumerate(self._elastic_tests):
            row = existing_rows + i
            table.setRowCount(row + 1)

            # Build a pseudo-instance dict so the selection handler can
            # distinguish elastic tests from specimens via the URI prefix.
            instance_data = {
                'uri': test['uri'],
                'file_path': test['file_path'],
                f"{DYN_NS}hasTestID": test['test_id'],
                f"{DYN_NS}hasTestDate": test['test_date'],
                '_is_elastic': True,
            }

            # Map elastic metadata into specimen table columns
            cell_values = {}
            cell_values[f"{DYN_NS}hasSpecimenID"] = test['test_id']
            cell_values[f"{DYN_NS}hasMaterial"] = test['test_date']
            cell_values[f"{DYN_NS}hasShape"] = "Elastic Test"

            for col_idx, prop in enumerate(display_props):
                text = str(cell_values.get(prop, ""))
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if col_idx == 0:
                    item.setData(Qt.ItemDataRole.UserRole, instance_data)
                table.setItem(row, col_idx, item)

        table.setSortingEnabled(True)

    def _on_error(self, error: str) -> None:
        """Handle error from entity selector."""
        self.set_status(f"Error: {error}", is_error=True)

    def _load_specimen_details(self, specimen_metadata: Dict[str, Any]) -> None:
        """Load full specimen details and update state.

        Args:
            specimen_metadata: Basic specimen metadata from selector
        """
        try:
            specimen_uri = specimen_metadata.get('uri')
            if not specimen_uri:
                self.logger.warning("No URI in specimen metadata")
                return

            # When the specimen changes, reset flags and downstream state
            # so validatePage re-checks for a previous test on the new
            # specimen and stale form data does not leak forward.
            # Also clear cumulative validation graphs so stale page graphs
            # from a prior analysis don't contaminate the new one.
            if specimen_uri != self.state.specimen_uri:
                self.state._loaded_from_previous = False
                self.state.page_graphs = {}
                self.state.reset_from_stage(2)

            # Load full specimen data if not already loaded
            if 'file_path' not in specimen_metadata or len(specimen_metadata) < 10:
                # Need to load full data
                if self.query_builder:
                    full_data = self.query_builder.load_full_instance_data(specimen_uri)
                    if full_data:
                        full_data['uri'] = specimen_uri
                        full_data['file_path'] = specimen_metadata.get('file_path', '')
                        specimen_metadata = full_data

            # Update state
            self.state.specimen_uri = specimen_uri
            self.state.specimen_data = specimen_metadata
            self.state.specimen_id = specimen_metadata.get(
                f"{DYN_NS}hasSpecimenID",
                specimen_uri.split('#')[-1] if '#' in specimen_uri else specimen_uri
            )

            self.set_status(f"Selected: {self.state.specimen_id}")
            self.logger.info(f"Selected specimen: {self.state.specimen_id}")

        except Exception as e:
            self.logger.error(f"Failed to load specimen details: {e}")
            self.set_status(f"Error: {e}", is_error=True)
