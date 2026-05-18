"""
Left-side action panel — logo, current-user selector, quick actions, recent files.

Role
----
The chrome at the left edge of the main DynaMat window. Provides:

* DynaMat logo header
* ``dyn:User`` selector populated from the loaded ontology — drives
  metadata attribution (``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy``)
  for every form save during the session
* Quick-action buttons (new specimen, new test, search, validate)
* Recent-files list

The widget is bound to an :class:`OntologyManager` at construction so
the user combo can be filled from ``dyn:User`` individuals via the
domain query layer. All other features are pure UI plumbing.

Ontology Terms
--------------
- ``dyn:User`` — class queried for the user combo entries
- ``dyn:Specimen`` — class URI emitted on the ``new_instance`` signal
  when the user clicks "New Specimen"
- ``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy`` — properties consumers
  set from the user URI surfaced by :meth:`get_selected_user`

Related Modules
---------------
- :mod:`dynamat.ontology.manager` — supplies ``dyn:User`` instances
- :mod:`dynamat.gui.widgets.terminal_widget` — sibling chrome on the
  right
"""

import logging
import os
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...ontology import OntologyManager
from ...ontology.core.namespace_manager import NamespaceManager

logger = logging.getLogger(__name__)


_USER_CLASS_URI = "https://dynamat.utep.edu/ontology#User"
_SPECIMEN_CLASS_URI = "https://dynamat.utep.edu/ontology#Specimen"

_MAX_RECENT_FILES = 10


class ActionPanelWidget(QWidget):
    """
    Left-side action panel for the main window.

    Composes four sections vertically: logo, user selector, quick
    actions, recent files. The user selector queries ``dyn:User``
    individuals from the supplied :class:`OntologyManager` and emits
    :attr:`user_changed` whenever the selection changes — downstream
    consumers (specimen forms, test wizards) listen for this to set
    ``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy`` on saves.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology used to populate the user combo via
        ``domain_queries.get_instances_of_class('dyn:User')``.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    ontology_manager : OntologyManager
        Reference held so the user combo can be re-populated on
        ontology reload (future hook).
    recent_files : list of str
        Recent specimen / test file paths, most recent first. Capped at
        :data:`_MAX_RECENT_FILES`.
    user_selector : QComboBox or None
        Set by :meth:`_create_user_selector`; ``None`` until UI build.
    new_instance : pyqtSignal[str]
        Emitted with a class URI when the user clicks a "New X" action.
    recent_file_opened : pyqtSignal[str]
        Emitted with a file path when the user double-clicks a recent
        files entry.
    user_changed : pyqtSignal[str]
        Emitted with a ``dyn:User`` URI whenever the user-combo
        selection changes to a real user (not the placeholder).

    See Also
    --------
    TerminalWidget : Sibling chrome on the right side of the main window.
    """

    new_instance = pyqtSignal(str)
    recent_file_opened = pyqtSignal(str)
    user_changed = pyqtSignal(str)

    def __init__(
        self,
        ontology_manager: OntologyManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self.ontology_manager = ontology_manager
        self.recent_files: list[str] = []
        self.user_selector: QComboBox | None = None

        self._setup_ui()
        self._load_recent_files()

        logger.info("Action panel widget initialized")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the four-section vertical layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(10)

        self._create_logo_section(layout)
        self._create_user_selector(layout)
        self._create_quick_actions_group(layout)
        self._create_recent_files_group(layout)

        layout.addStretch()

    def _create_logo_section(self, parent_layout: QVBoxLayout) -> None:
        """
        Add the DynaMat logo at the top of the panel.

        Falls back to a styled text label if ``misc/Dynamat_Icon.png``
        cannot be resolved relative to the source tree.
        """
        logo_label = QLabel()
        logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Resolve misc/Dynamat_Icon.png relative to the project root.
        current_file = os.path.abspath(__file__)
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
        )
        logo_path = os.path.join(project_root, "misc", "Dynamat_Icon.png")

        if os.path.exists(logo_path):
            pixmap = QPixmap(logo_path)
            scaled_pixmap = pixmap.scaledToWidth(
                220, Qt.TransformationMode.SmoothTransformation
            )
            logo_label.setPixmap(scaled_pixmap)
            logger.info(f"DynaMat logo loaded from {logo_path}")
        else:
            logo_label.setText("DynaMat Platform")
            logo_label.setStyleSheet(
                "font-weight: bold; font-size: 14px; padding: 10px;"
            )
            logger.warning(f"Logo not found at {logo_path}")

        parent_layout.addWidget(logo_label)

        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        parent_layout.addWidget(separator)

    def _create_user_selector(self, parent_layout: QVBoxLayout) -> None:
        """
        Build the ``dyn:User`` selector group.

        Queries every ``dyn:User`` individual from the ontology via
        ``domain_queries.get_instances_of_class``. The combo's first
        entry is a "Select User..." placeholder; real entries follow,
        each storing the user URI as item data.
        """
        group = QGroupBox("Current User")
        layout = QVBoxLayout(group)

        self.user_selector = QComboBox()
        self.user_selector.setToolTip(
            "Select the current user for metadata tracking"
        )
        self.user_selector.addItem("Select User...")

        try:
            users = self.ontology_manager.domain_queries.get_instances_of_class(
                _USER_CLASS_URI
            )
            if users:
                for user in users:
                    user_uri = user["uri"]
                    user_label = user.get(
                        "label", NamespaceManager.extract_local_name(user_uri),
                    )
                    self.user_selector.addItem(user_label, user_uri)
                logger.info(f"Loaded {len(users)} user(s) into user selector")
            else:
                logger.warning("No User individuals found in ontology")
                self.user_selector.addItem("No users available")
                self.user_selector.setEnabled(False)
        except Exception as exc:
            logger.error(f"Failed to load users from ontology: {exc}")
            self.user_selector.addItem("Error loading users")
            self.user_selector.setEnabled(False)

        self.user_selector.currentIndexChanged.connect(self._on_user_changed)

        layout.addWidget(self.user_selector)
        parent_layout.addWidget(group)

    def _create_quick_actions_group(self, parent_layout: QVBoxLayout) -> None:
        """Build the "Quick Actions" button column."""
        group = QGroupBox("Quick Actions")
        layout = QVBoxLayout(group)

        new_specimen_btn = QPushButton("New Specimen")
        new_specimen_btn.setToolTip("Create a new specimen instance")
        new_specimen_btn.clicked.connect(
            lambda: self.new_instance.emit(_SPECIMEN_CLASS_URI)
        )
        layout.addWidget(new_specimen_btn)

        new_test_btn = QPushButton("New Test")
        new_test_btn.setToolTip("Create a new test instance")
        new_test_btn.setEnabled(False)  # placeholder until wizard wiring lands
        layout.addWidget(new_test_btn)

        search_btn = QPushButton("Search Database")
        search_btn.setToolTip("Search existing specimens and tests")
        search_btn.clicked.connect(self._show_search_dialog)
        layout.addWidget(search_btn)

        validate_btn = QPushButton("Validate All")
        validate_btn.setToolTip("Validate current data against ontology")
        validate_btn.clicked.connect(self._validate_current_data)
        layout.addWidget(validate_btn)

        parent_layout.addWidget(group)

    def _create_recent_files_group(self, parent_layout: QVBoxLayout) -> None:
        """Build the "Recent Files" list group with clear button."""
        group = QGroupBox("Recent Files")
        layout = QVBoxLayout(group)

        self.recent_list = QListWidget()
        self.recent_list.setMaximumHeight(120)
        self.recent_list.itemDoubleClicked.connect(self._open_recent_file)
        layout.addWidget(self.recent_list)

        clear_recent_btn = QPushButton("Clear Recent")
        clear_recent_btn.setMaximumHeight(25)
        clear_recent_btn.clicked.connect(self._clear_recent_files)
        layout.addWidget(clear_recent_btn)

        parent_layout.addWidget(group)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_user_changed(self, index: int) -> None:
        """
        Forward a real user selection through :attr:`user_changed`.

        Index ``0`` is the placeholder and ignored.
        """
        if index <= 0 or self.user_selector is None:
            return
        user_uri = self.user_selector.itemData(index)
        if user_uri:
            self.user_changed.emit(user_uri)
            logger.info(
                f"User changed to: {self.user_selector.currentText()} ({user_uri})"
            )

    def _open_recent_file(self, item: QListWidgetItem) -> None:
        """Emit :attr:`recent_file_opened` with the clicked entry's path."""
        file_path = item.text()
        self.recent_file_opened.emit(file_path)
        logger.info(f"Recent file opened: {file_path}")

    def _clear_recent_files(self) -> None:
        """Empty the recent-files list and persist."""
        self.recent_files.clear()
        self.recent_list.clear()
        self._save_recent_files()
        logger.info("Recent files cleared")

    def _show_search_dialog(self) -> None:
        """Placeholder dialog for the unimplemented search feature."""
        QMessageBox.information(
            self,
            "Search Database",
            "Database search functionality will be implemented with the database interface.",
        )

    def _validate_current_data(self) -> None:
        """Placeholder dialog for the unimplemented "validate all" feature."""
        QMessageBox.information(
            self,
            "Validation",
            "Data validation will be performed based on the current activity.",
        )

    # ------------------------------------------------------------------
    # Recent files
    # ------------------------------------------------------------------

    def _add_recent_file(self, file_path: str) -> None:
        """
        Promote a path to the top of the recent list.

        If ``file_path`` already exists in the list it is moved to the
        front rather than duplicated. The list is capped at
        :data:`_MAX_RECENT_FILES`.
        """
        if file_path in self.recent_files:
            self.recent_files.remove(file_path)

        self.recent_files.insert(0, file_path)
        if len(self.recent_files) > _MAX_RECENT_FILES:
            self.recent_files = self.recent_files[:_MAX_RECENT_FILES]

        self._update_recent_files_display()
        self._save_recent_files()

    def _update_recent_files_display(self) -> None:
        """Re-render the QListWidget from :attr:`recent_files`."""
        self.recent_list.clear()
        for file_path in self.recent_files:
            item = QListWidgetItem(file_path)
            item.setToolTip(file_path)
            self.recent_list.addItem(item)

    def _load_recent_files(self) -> None:
        """Load recent files from settings (placeholder — currently empty)."""
        # Persistent settings integration is a future hook; for now the
        # list is in-memory only.
        self.recent_files = []
        self._update_recent_files_display()

    def _save_recent_files(self) -> None:
        """Save recent files to settings (placeholder — currently no-op)."""
        # Persistent settings integration is a future hook.
        pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_selected_user(self) -> str | None:
        """
        Return the URI of the currently selected ``dyn:User``.

        Returns
        -------
        str or None
            ``dyn:User`` instance URI when a real user is selected,
            ``None`` when the placeholder is active or the selector
            failed to populate.
        """
        if self.user_selector and self.user_selector.currentIndex() > 0:
            return self.user_selector.currentData()
        return None
