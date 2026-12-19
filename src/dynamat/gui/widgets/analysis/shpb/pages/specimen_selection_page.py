"""
Wizard page 1 — pick a specimen or elastic calibration test.

Role
----
The SHPB pathway pivot. Subclasses
:class:`SpecimenSelectionPageBase` to add SHPB-specific behaviour:
inject previously exported elastic calibration tests into the
specimen table (via :func:`discover_elastic_tests`), expose a "Start
Elastic Calibration Test" button, and offer to prefill wizard state
from a prior :class:`SHPBCompression` test or elastic test TTL using
:class:`TestTTLLoader`. The user's pick determines
``state.is_elastic`` and seeds either a fresh material-test analysis
or a re-analysis of an existing test.

Ontology Terms
--------------
- ``dyn:Specimen`` — class targeted by the selector
- ``dyn:ElasticTest`` — sentinel test type for bar-on-bar elastic
  calibration runs (no specimen)
- ``dyn:hasSHPBCompressionTest`` — link from specimen to its prior
  SHPB test, used to detect re-analysis candidates

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared.pages` — supplies the
  reusable :class:`SpecimenSelectionPageBase`
- :mod:`dynamat.ontology.query` — supplies
  :func:`discover_elastic_tests`
- :mod:`dynamat.mechanical.shpb.io.ttl_loader` — the single SHPB TTL→params
  parser; rebuilds :class:`SHPBAnalysisState` from a prior test TTL
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QCheckBox, QMessageBox, QPushButton, QTableWidgetItem

from ...shared.pages import SpecimenSelectionPageBase
from ......config import config
from ......ontology.query import discover_elastic_tests
from ..constants import DYN_NS
from ......mechanical.shpb.io import TestTTLLoader
from ......ontology.kept_analyses import KEPT_DIR
from ......ontology.payload_checksum import DIFFERS
from .....sync_ui import push_saved_paths

logger = logging.getLogger(__name__)

# Sentinel URI prefix for elastic test entries injected into the specimen table
_ELASTIC_URI_PREFIX = f"{DYN_NS}ELASTIC_"


def _raw_file_notice(loader: TestTTLLoader) -> str:
    """What to add to the load message when the raw CSV is not the recorded one."""
    if loader.raw_file_status == DIFFERS:
        return ". The raw file changed after this test was saved"
    return ""


class SpecimenSelectionPage(SpecimenSelectionPageBase):
    """SHPB specimen selection page with elastic-test integration.

    Extends :class:`SpecimenSelectionPageBase` with three SHPB-specific
    behaviours:

    1. Injects discovered elastic tests as extra rows in the specimen
       table (suppressed when a material filter is active or the
       "Show Elastic Tests" toggle is off).
    2. Exposes a "Start Elastic Calibration Test" button for fresh
       bar-on-bar runs without a specimen.
    3. Offers a "Load Previous Test" dialog when the selected specimen
       has a linked SHPB test, or when the user picks an existing
       elastic test row.

    PROVIDES adds ``dyn:hasTestType`` on top of the base's
    ``dyn:performedOn`` since the elastic-vs-experimental choice is
    settled here.
    """

    REQUIRES: tuple[str, ...] = ()
    PROVIDES: tuple[str, ...] = (
        "dyn:performedOn",
        "dyn:hasTestType",
    )

    _dyn_ns: str = DYN_NS

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Select Specimen or Elastic Test")
        self.setSubTitle(
            "Choose a specimen from the database, load a previous elastic "
            "test, or start a new one."
        )

        # Cached elastic test metadata from discovery
        self._elastic_tests: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # UI extensions
    # ------------------------------------------------------------------

    def _setup_extra_ui(self, layout) -> None:
        """Append the elastic-tests toggle and calibration button."""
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

        self._elastic_btn = QPushButton("Start Elastic Calibration Test")
        self._elastic_btn.setToolTip(
            "Start a bar-to-bar elastic test without a specimen. "
            "Used for equipment calibration and alignment verification."
        )
        self._elastic_btn.clicked.connect(self._start_elastic_test)
        layout.addWidget(self._elastic_btn)

        self._delete_test_btn = QPushButton("Delete Selected Test")
        self._delete_test_btn.setToolTip(
            "Permanently delete the SHPB test recorded on the selected "
            "specimen (its TTL + raw/processed data), or the selected "
            "elastic test. Blocked when a calibration trained on the test."
        )
        self._delete_test_btn.clicked.connect(self._delete_selected_test)
        layout.addWidget(self._delete_test_btn)

    # ------------------------------------------------------------------
    # Pathway state reset
    # ------------------------------------------------------------------

    def _reset_pathway_state(self) -> None:
        """Reset all SHPB downstream state on page entry."""
        self.state.reset_from_stage(1)

    def _reset_for_reentry(self) -> None:
        """Reset transient flags when the page becomes visible again.

        Handles the case where the user navigated forward (dialog was
        answered) and then came back — the dialog must re-appear so the
        user can reconsider their choice.
        """
        self.state._loaded_from_previous = False
        self._forwarded_specimen_uri = None

    def _on_specimen_changed(self, new_specimen_uri: str) -> None:
        """Start a specimen test from a clean state, elastic mode included.

        Stage 1, not 2: picking a specimen also leaves elastic mode.
        ``initializePage`` does not run on Back, so after a new elastic
        test (or a click on an elastic row) this is the only place
        ``state.is_elastic`` is cleared.
        """
        self.state.reset_from_stage(1)

    # ------------------------------------------------------------------
    # Special-row handling: elastic tests in the table
    # ------------------------------------------------------------------

    def _handle_special_selection(self, data: Dict[str, Any]) -> bool:
        """Intercept selections of injected elastic-test rows."""
        if not data.get("_is_elastic"):
            return False
        self._select_elastic_test(data)
        return True

    def _select_elastic_test(self, data: Dict[str, Any]) -> None:
        """Switch to elastic-test mode using the picked row."""
        if not self.state.is_elastic or self.state.specimen_uri != data.get("uri"):
            self.state.reset_from_stage(2)
            self.state._loaded_from_previous = False
            self.state.page_graphs = {}

        self.state.is_elastic = True
        self.state.specimen_uri = data.get("uri")
        self.state.specimen_id = None
        self.state.specimen_data = data
        self._forwarded_specimen_uri = None
        test_id = data.get(f"{DYN_NS}hasTestID", "")
        self.set_status(f"Selected elastic test: {test_id}")

    # ------------------------------------------------------------------
    # Extra-row injection
    # ------------------------------------------------------------------

    def _inject_extra_rows(self, specimen_count: int) -> None:
        """Append elastic-test rows when filters allow.

        Elastic tests are suppressed when (a) the user has turned off
        the "Show Elastic Tests" toggle or (b) a material filter is
        active in the entity selector — elastic tests carry no
        specimen or material association so surfacing them under a
        material filter would be misleading.
        """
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

        for i, test in enumerate(self._elastic_tests):
            row = existing_rows + i
            table.setRowCount(row + 1)

            # Pseudo-instance dict so the selection handler can
            # distinguish elastic tests from specimens via _is_elastic.
            instance_data = {
                "uri": test["uri"],
                "file_path": test["file_path"],
                f"{DYN_NS}hasTestID": test["test_id"],
                f"{DYN_NS}hasTestDate": test["test_date"],
                "_is_elastic": True,
            }

            cell_values = {
                f"{DYN_NS}hasSpecimenID": test["test_id"],
                f"{DYN_NS}hasMaterial": test["test_date"],
                f"{DYN_NS}hasShape": "Elastic Test",
            }

            for col_idx, prop in enumerate(display_props):
                text = str(cell_values.get(prop, ""))
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if col_idx == 0:
                    item.setData(Qt.ItemDataRole.UserRole, instance_data)
                table.setItem(row, col_idx, item)

        table.setSortingEnabled(True)

    # ------------------------------------------------------------------
    # Elastic-mode entry points
    # ------------------------------------------------------------------

    def _start_elastic_test(self) -> None:
        """Start elastic bar-to-bar calibration test (no specimen).

        Whatever an earlier pick left (a loaded test's raw data, ID and
        ``loaded_test_ttl``) is dropped; a new elastic test already under
        way is resumed.  The table selection is cleared too: a row left
        highlighted emits no selection change when clicked again, so it
        could not be picked after Back.
        """
        if not self.state.is_elastic or self.state.specimen_uri is not None:
            self.state.reset_from_stage(1)
        if self._entity_selector:
            self._entity_selector.clear_selection()
        self.state.is_elastic = True
        self.state.specimen_uri = None
        self.state.specimen_id = None
        self.state.specimen_data = None
        self.state._loaded_from_previous = True  # Skip previous-test dialog
        self._forwarded_specimen_uri = None
        self.set_status("Elastic calibration test mode")
        self.logger.info("Starting elastic bar-to-bar calibration test")
        self.wizard().next()

    # ------------------------------------------------------------------
    # validatePage override (custom flow with elastic + load-previous)
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Validate before allowing Next.

        Custom flow rather than the base implementation: handles three
        modes (new elastic test, prior elastic test row, regular
        specimen) and offers to prefill from a previous SHPBCompression
        test TTL when one is linked to the chosen specimen.
        """
        # Elastic mode: new elastic test (button) or already loaded/dismissed
        if self.state.is_elastic and self.state._loaded_from_previous:
            return True

        # Elastic mode: selected a previous elastic test from the table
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
                    return False

        self._forwarded_specimen_uri = self.state.specimen_uri
        return True

    # ------------------------------------------------------------------
    # Previous-test loading
    # ------------------------------------------------------------------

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

        file_path_str = data.get("file_path") if data else None
        if not file_path_str:
            self.show_warning("Error", "Could not locate the elastic test TTL file.")
            return None

        ttl_path = Path(file_path_str)
        if not ttl_path.exists():
            self.show_warning("File Not Found", f"Test file not found: {ttl_path}")
            return None

        loader = TestTTLLoader(qudt_manager=self.qudt_manager, ontology_graph=self.ontology_manager.graph)
        success = loader.load(ttl_path, self.state)

        if success:
            self.set_status(f"Loaded elastic test: {test_id}" + _raw_file_notice(loader))
            self.logger.info(f"Loaded previous elastic test from {ttl_path}")
            return True

        self.show_warning("Load Failed", "Failed to parse the elastic test TTL.")
        return None

    def _offer_load_previous(self, test_ref) -> Optional[bool]:
        """Show dialog asking whether to load a previous test.

        Args:
            test_ref: URI string (or list) of the linked SHPBCompression test.

        Returns:
            True if previous test was loaded, False if user chose new analysis,
            None if dialog was dismissed without a valid choice.
        """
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
        # ActionRole for both so Qt does not auto-assign either as the
        # escape button when the user presses Escape / X.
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

        ttl_path = self._find_test_ttl(test_uri)
        if ttl_path is None:
            self.show_warning(
                "File Not Found",
                "Could not locate the test TTL file for the previous analysis.",
            )
            return None

        loader = TestTTLLoader(qudt_manager=self.qudt_manager, ontology_graph=self.ontology_manager.graph)
        success = loader.load(ttl_path, self.state)

        if success:
            self.set_status("Loaded previous test parameters" + _raw_file_notice(loader))
            self.logger.info(f"Loaded previous test from {ttl_path}")
            return True
        else:
            self.show_warning(
                "Load Failed",
                "Failed to parse the previous test TTL. Starting with empty state.",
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

        # resolve_specimen_dir searches both specimen roots (syncable +
        # restricted) so tests on export-controlled specimens are found.
        specimen_dir = config.resolve_specimen_dir(self.state.specimen_id)

        specimen_id_underscore = self.state.specimen_id.replace("-", "_")
        alt_specimen_dir = config.resolve_specimen_dir(specimen_id_underscore)

        for sdir in (specimen_dir, alt_specimen_dir):
            if not sdir.exists():
                continue

            test_local = test_uri.split("#")[-1] if "#" in test_uri else test_uri.split("/")[-1]

            ttl_path = sdir / f"{test_local}.ttl"
            if ttl_path.exists():
                return ttl_path

            for variant in (
                test_local.replace("-", "_"),
                test_local.replace("_", "-"),
            ):
                ttl_path = sdir / f"{variant}.ttl"
                if ttl_path.exists():
                    return ttl_path

            matches = list(sdir.glob("*SHPBTest*.ttl"))
            if matches:
                return matches[0]

        return None

    # ------------------------------------------------------------------
    # Test deletion
    # ------------------------------------------------------------------

    def _delete_selected_test(self) -> None:
        """Permanently delete the test on the currently selected specimen / elastic row.

        For a specimen SHPB test: removes the test TTL plus every
        ``{TestID}*`` artefact under the specimen folder root, ``raw/``,
        and ``processed/`` and the copies kept for saved runs
        (``analyses/``), then strips the
        ``dyn:hasSHPBCompressionTest`` back-link from the specimen TTL.
        For an elastic test: removes the whole ``ELASTIC_{TestID}/``
        folder (no specimen back-link exists).

        Blocked — with the dependent named — when a calibration activity
        still names the test.
        """
        from ......ontology.query import calibrations_using_tests

        data = self.state.specimen_data or {}

        # Elastic test path: the row carries its own file_path; the test
        # is a self-contained folder under ELASTIC_DIR.
        if self.state.is_elastic:
            test_id = data.get(f"{DYN_NS}hasTestID", "")
            # Only an elastic row's parent folder is the test's own: a
            # specimen row's is the whole specimen.
            file_path_str = data.get("file_path") if data.get("_is_elastic") else None
            if not file_path_str:
                self.show_warning("No Test Selected", "Select an elastic test row to delete.")
                return
            test_dir = Path(file_path_str).parent
            test_uri = str(data.get("uri", ""))
            blockers = calibrations_using_tests(self.ontology_manager, {test_uri})
            if self._block_on_referrers(blockers):
                return
            if not self._confirm_test_delete(test_id or test_dir.name, [test_dir]):
                return
            self._do_delete(
                [test_dir], test_id=test_id or test_dir.name,
                specimen_ttl=None, link_pred=None, test_uri=None,
            )
            return

        # Specimen SHPB test path.
        test_ref = data.get(f"{DYN_NS}hasSHPBCompressionTest")
        if not test_ref:
            self.show_warning(
                "No Test To Delete",
                "The selected specimen has no recorded SHPB test.",
            )
            return
        if isinstance(test_ref, list):
            test_ref = test_ref[0]
        test_uri = str(test_ref)

        ttl_path = self._find_test_ttl(test_uri)
        if ttl_path is None:
            self.show_warning(
                "File Not Found",
                "Could not locate the test TTL file to delete.",
            )
            return

        blockers = calibrations_using_tests(self.ontology_manager, {test_uri})
        if self._block_on_referrers(blockers):
            return

        specimen_dir = ttl_path.parent
        test_id = ttl_path.stem  # e.g. DYNML_SS316_0040_SHPBTest
        artifacts = self._gather_test_artifacts(specimen_dir, test_id)

        if not self._confirm_test_delete(test_id, artifacts):
            return

        specimen_ttl = next(iter(specimen_dir.glob("*_specimen.ttl")), None)
        self._do_delete(
            artifacts,
            test_id=test_id,
            specimen_ttl=specimen_ttl,
            link_pred=f"{DYN_NS}hasSHPBCompressionTest",
            test_uri=test_uri,
        )

    def _gather_test_artifacts(self, specimen_dir: Path, test_id: str) -> List[Path]:
        """Return every ``{test_id}*`` file under the specimen folder root / raw / processed, and the test's kept copies."""
        artifacts: List[Path] = []
        artifacts.extend(specimen_dir.glob(f"{test_id}*.ttl"))
        for sub in ("raw", "processed"):
            subdir = specimen_dir / sub
            if subdir.exists():
                artifacts.extend(subdir.glob(f"{test_id}*"))
        artifacts.extend(record.parent for record in specimen_dir.glob(f"{KEPT_DIR}/*/{test_id}.ttl"))
        return sorted(set(artifacts))

    def _block_on_referrers(self, blockers) -> bool:
        """If *blockers* is non-empty, show a blocking dialog and return True."""
        if not blockers:
            return False
        ns = self.ontology_manager.namespace_manager
        names = "\n".join(
            f"  • {ns.extract_local_name(b.referrer_uri)} "
            f"(uses {ns.extract_local_name(b.target_uri)})"
            for b in blockers
        )
        self.show_warning(
            "Delete Blocked — Calibration Depends On This",
            "This test cannot be deleted because it is used by a "
            f"calibration activity:\n\n{names}\n\n"
            "Delete the dependent calibration run(s) first, then retry.",
        )
        return True

    def _confirm_test_delete(self, test_id: str, artifacts: List[Path]) -> bool:
        """Show the confirm dialog listing *artifacts*; return True on Yes."""
        listing = "\n".join(f"  • {p.name}" for p in artifacts) or "  (no files found)"
        reply = QMessageBox.question(
            self,
            "Confirm Delete Test",
            f"Permanently delete test {test_id}?\n\n"
            f"The following will be removed:\n{listing}\n\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _do_delete(self, artifacts, test_id, specimen_ttl, link_pred, test_uri) -> None:
        """Delete *artifacts*, strip the specimen back-link, push, refresh state."""
        from .....parsers import rdf_core

        try:
            for path in artifacts:
                rdf_core.safe_delete_path(path)
            if specimen_ttl is not None and link_pred and test_uri:
                specimen_uri = self.state.specimen_uri
                rdf_core.remove_triple(
                    specimen_ttl, specimen_uri, link_pred, test_uri,
                    self.ontology_manager.namespace_manager,
                )
        except Exception as e:
            self.logger.error(f"Failed to delete test: {e}", exc_info=True)
            self.show_warning("Delete Failed", f"Failed to delete test:\n\n{e}")
            return

        push_saved_paths(
            self.get_main_window(),
            f"shpb test: delete {test_id.replace('-', '_')}",
            [*artifacts, specimen_ttl] if specimen_ttl is not None else artifacts,
        )

        self.ontology_manager.bump_disk_reload_count()
        # Drop the now-gone link from the in-memory selection so the
        # load-previous prompt does not re-offer it.
        if self.state.specimen_data and link_pred:
            self.state.specimen_data.pop(link_pred, None)
        self.state.reset_from_stage(2)
        self.state._loaded_from_previous = False
        self.set_status("Test deleted")
        QMessageBox.information(self, "Deleted", "The test was permanently deleted.")
