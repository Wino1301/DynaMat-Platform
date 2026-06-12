"""
Modal dialog wrapper around :class:`EntitySelectorWidget`.

Role
----
Wraps the embedded selector in a standard Load / Cancel dialog for
"open existing" prompts. Exposes a one-shot
:meth:`EntitySelectorDialog.select_entity` static method that opens,
runs the selector, and returns the selected dict in a single call.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.entity_selector.entity_selector_widget`
  — embedded body of the dialog
- :mod:`dynamat.gui.widgets.forms.specimen_form` — typical caller via
  the "Load Existing" affordance
"""

import logging
from typing import Any, Dict, Optional

from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .entity_selector_config import EntitySelectorConfig
from .entity_selector_widget import EntitySelectorWidget

logger = logging.getLogger(__name__)


class EntitySelectorDialog(QDialog):
    """
    Modal "select an entity" dialog with Load / Cancel buttons.

    Wraps :class:`EntitySelectorWidget` plus a standard button row.
    Double-clicking a row in the embedded selector accepts the dialog;
    the explicit Load button does the same and is enabled only after
    a row is selected.

    Parameters
    ----------
    config : EntitySelectorConfig
        Forwarded to the embedded selector.
    query_builder : InstanceQueryBuilder or None, optional
        Forwarded to the embedded selector for SPARQL-driven loads.
    ontology_manager : OntologyManager or None, optional
        Forwarded to the embedded selector for filter-option queries.
    title : str, optional
        Window title. Default ``"Select Entity"``.
    parent : QWidget or None, optional
        Standard Qt parent.

    See Also
    --------
    EntitySelectorWidget : Embedded body.
    EntitySelectorDialog.select_entity : Static one-shot helper.

    Examples
    --------
    Static one-shot (preferred):

    >>> config = EntitySelectorConfig.from_ontology(           # doctest: +SKIP
    ...     class_uri="https://dynamat.utep.edu/ontology#Specimen",
    ...     ontology_manager=om,
    ... )
    >>> data = EntitySelectorDialog.select_entity(             # doctest: +SKIP
    ...     config=config, query_builder=qb, title="Load Specimen", parent=self,
    ... )

    Manual instantiation (for advanced cases):

    >>> dialog = EntitySelectorDialog(config, query_builder=qb)  # doctest: +SKIP
    >>> if dialog.exec() == QDialog.DialogCode.Accepted:         # doctest: +SKIP
    ...     data = dialog.get_selected_data()
    """

    def __init__(
        self,
        config: EntitySelectorConfig,
        query_builder=None,
        ontology_manager=None,
        title: str = "Select Entity",
        parent=None,
        header_widget: Optional[QWidget] = None,
    ):
        """
        Initialize the entity selector dialog.

        Args:
            config: EntitySelectorConfig defining widget behavior
            query_builder: InstanceQueryBuilder for SPARQL queries
            ontology_manager: OntologyManager for loading individuals
            title: Dialog window title
            parent: Parent widget
            header_widget: Optional caller-owned widget inserted above the
                embedded selector (e.g. a kind chooser on the search bar).
                Purely additive — omit for the standard single-class dialog.
                Pair with :meth:`rebuild_selector` to swap the underlying
                source when the header widget changes.
        """
        super().__init__(parent)

        self.config = config
        self.logger = logging.getLogger(__name__)

        # Selected data
        self._selected_data: Optional[Dict[str, Any]] = None
        self._ontology_manager = ontology_manager
        self._main_layout: Optional[QVBoxLayout] = None

        # Setup dialog
        self.setWindowTitle(title)
        self.setModal(True)
        self.resize(900, 600)

        self._setup_ui(config, query_builder, ontology_manager, header_widget)

    def _setup_ui(
        self,
        config: EntitySelectorConfig,
        query_builder,
        ontology_manager,
        header_widget: Optional[QWidget] = None,
    ):
        """Setup the dialog UI."""
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        self._main_layout = layout

        # Title/instruction label
        title_label = QLabel("Select an entity:")
        title_font = QFont()
        title_font.setPointSize(10)
        title_font.setBold(True)
        title_label.setFont(title_font)
        layout.addWidget(title_label)

        # Optional caller-supplied header (e.g. a kind chooser). Inserted
        # between the title and the selector so it reads as a search-bar
        # control. No-op for the standard single-class dialog.
        if header_widget is not None:
            layout.addWidget(header_widget)

        # Entity selector widget
        self._selector = EntitySelectorWidget(
            config=config,
            query_builder=query_builder,
            ontology_manager=ontology_manager,
            parent=self
        )

        # Connect double-click to accept
        self._selector.entity_selected.connect(self._on_entity_selected)
        self._selector.selection_changed.connect(self._on_selection_changed)
        self._selector.error_occurred.connect(self._on_error)

        layout.addWidget(self._selector)

        # Button row
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        # Load button (disabled until selection)
        self._load_button = QPushButton("Load")
        self._load_button.setDefault(True)
        self._load_button.setEnabled(False)
        self._load_button.clicked.connect(self._on_load_clicked)
        button_layout.addWidget(self._load_button)

        # Cancel button
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(cancel_button)

        layout.addLayout(button_layout)

    def _on_selection_changed(self, data: Dict[str, Any]):
        """Handle selection change - enable load button."""
        self._load_button.setEnabled(True)

    def _on_entity_selected(self, data: Dict[str, Any]):
        """Handle double-click selection - accept dialog."""
        self._selected_data = data
        self.accept()

    def _on_load_clicked(self):
        """Handle Load button click."""
        # Get selected entity
        entity = self._selector.get_selected_entity()

        if not entity:
            QMessageBox.warning(
                self,
                "No Selection",
                "Please select an entity first."
            )
            return

        # Load full data
        uri = entity.get('uri')
        if uri:
            full_data = self._selector.load_full_entity_data(uri)
            if full_data:
                full_data['file_path'] = entity.get('file_path', '')
                self._selected_data = full_data
                self.accept()
                return

        # Fallback to metadata
        self._selected_data = entity
        self.accept()

    def _on_error(self, error: str):
        """Handle errors from selector."""
        QMessageBox.warning(
            self,
            "Error",
            f"An error occurred:\n\n{error}"
        )

    # ============================================================================
    # PUBLIC METHODS
    # ============================================================================

    def get_selected_data(self) -> Optional[Dict[str, Any]]:
        """
        Get the selected entity data.

        Returns:
            Dictionary with full entity data, or None if cancelled
        """
        return self._selected_data

    def get_selector(self) -> EntitySelectorWidget:
        """
        Get the embedded EntitySelectorWidget.

        Useful for advanced customization.

        Returns:
            The EntitySelectorWidget instance
        """
        return self._selector

    def rebuild_selector(
        self,
        config: EntitySelectorConfig,
        query_builder=None,
        ontology_manager=None,
    ):
        """Swap the embedded selector for a new source (class + index).

        Used with ``header_widget`` to let a caller-owned control (e.g. a
        Manufacturing/FEA kind chooser) re-target the dialog at a
        different class without reopening it. Replaces the embedded
        :class:`EntitySelectorWidget` in place, reconnecting the standard
        signals; the Load button resets to disabled until a new row is
        picked.

        Parameters
        ----------
        config : EntitySelectorConfig
            New selector config (columns / filters for the new class).
        query_builder : InstanceQueryBuilder, optional
            Index over the new class's instances.
        ontology_manager : OntologyManager, optional
            Falls back to the manager passed at construction.
        """
        if self._main_layout is None or self._selector is None:
            return
        om = ontology_manager if ontology_manager is not None else self._ontology_manager
        self.config = config

        new_selector = EntitySelectorWidget(
            config=config,
            query_builder=query_builder,
            ontology_manager=om,
            parent=self,
        )
        new_selector.entity_selected.connect(self._on_entity_selected)
        new_selector.selection_changed.connect(self._on_selection_changed)
        new_selector.error_occurred.connect(self._on_error)

        self._main_layout.replaceWidget(self._selector, new_selector)
        self._selector.deleteLater()
        self._selector = new_selector
        self._selected_data = None
        if self._load_button is not None:
            self._load_button.setEnabled(False)

    def refresh(self):
        """Refresh the entity list."""
        self._selector.refresh()

    # ============================================================================
    # STATIC CONVENIENCE METHOD
    # ============================================================================

    @staticmethod
    def select_entity(
        config: EntitySelectorConfig,
        query_builder=None,
        ontology_manager=None,
        title: str = "Select Entity",
        parent=None
    ) -> Optional[Dict[str, Any]]:
        """
        Show a modal dialog and return selected entity data.

        This is a convenience method for quick entity selection.
        Returns None if the dialog is cancelled.

        Args:
            config: EntitySelectorConfig defining widget behavior
            query_builder: InstanceQueryBuilder for SPARQL queries
            ontology_manager: OntologyManager for loading individuals
            title: Dialog window title
            parent: Parent widget

        Returns:
            Dictionary with entity data, or None if cancelled

        Example:
            config = EntitySelectorConfig.from_ontology(
                class_uri="https://dynamat.utep.edu/ontology#Specimen",
                ontology_manager=om,
            )
            data = EntitySelectorDialog.select_entity(
                config=config,
                query_builder=qb,
                title="Load Specimen",
                parent=self
            )
            if data:
                self.load_specimen(data)
        """
        dialog = EntitySelectorDialog(
            config=config,
            query_builder=query_builder,
            ontology_manager=ontology_manager,
            title=title,
            parent=parent
        )

        if dialog.exec() == QDialog.DialogCode.Accepted:
            return dialog.get_selected_data()

        return None
