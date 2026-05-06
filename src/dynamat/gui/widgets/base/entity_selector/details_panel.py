"""
Composable details display panel for :class:`EntitySelectorWidget`.

Role
----
Renders a two-column grid (label, value) of properties for the
currently selected entity. Used as a child widget of the entity
selector but standalone-usable in any layout that needs to show a
fixed property list. Driven by ``EntitySelectorConfig.details_properties``;
falls back to ``display_properties`` when the details list is empty.

Ontology Terms
--------------
Patterns:
- ``qudt:QuantityValue`` — measurement values arrive as QV-shaped
  dicts (``{numericValue, unit, hasQuantityKind, ...}``) and are
  formatted as ``"<value> <unit>"`` for display by
  :meth:`_format_value`

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.entity_selector.entity_selector_widget`
  — primary embedder
- :mod:`dynamat.gui.widgets.base.entity_selector.entity_selector_config`
  — supplies the config dataclass driving the panel
"""

import logging
import re
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from .entity_selector_config import EntitySelectorConfig

logger = logging.getLogger(__name__)


class DetailsPanel(QWidget):
    """
    Two-column details grid driven by :class:`EntitySelectorConfig`.

    Each row pairs a bold right-aligned property label with a
    selectable, word-wrapped value. Values are formatted by
    :meth:`_format_value` to handle URI references, ``qudt:QuantityValue``
    dicts, and lists.

    Parameters
    ----------
    config : EntitySelectorConfig
        Drives which properties are rendered (via
        ``details_properties`` with fallback to ``display_properties``)
        and what labels they use.
    parent : QWidget or None, optional
        Standard Qt parent.

    See Also
    --------
    EntitySelectorWidget : Primary consumer.
    FilterPanel : Sibling editor for the filter row above the table.

    Examples
    --------
    >>> panel = DetailsPanel(config)         # doctest: +SKIP
    >>> panel.update_details(entity_data)    # doctest: +SKIP
    >>> panel.clear()                        # doctest: +SKIP
    """

    def __init__(
        self,
        config: EntitySelectorConfig,
        parent: Optional[QWidget] = None
    ):
        """
        Initialize the details panel.

        Args:
            config: EntitySelectorConfig with details configuration
            parent: Parent widget
        """
        super().__init__(parent)

        self.config = config
        self.logger = logging.getLogger(__name__)

        # Value labels keyed by property URI
        self._value_labels: Dict[str, QLabel] = {}

        self._setup_ui()

    def _setup_ui(self):
        """Setup the details panel UI."""
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # Create frame with border
        frame = QFrame()
        frame.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Sunken)

        # Grid layout for property labels and values
        grid = QGridLayout(frame)
        grid.setSpacing(8)
        grid.setContentsMargins(10, 10, 10, 10)

        # Get properties to display
        properties = self.config.get_normalized_details_properties()

        if not properties:
            # Default to display properties if details not specified
            properties = self.config.get_normalized_display_properties()

        if not properties:
            # Show placeholder if no properties configured
            placeholder = QLabel("No details properties configured")
            placeholder.setStyleSheet("color: gray; font-style: italic;")
            grid.addWidget(placeholder, 0, 0)
        else:
            # Create rows for each property
            for row, prop_uri in enumerate(properties):
                # Property label
                label_text = self.config.get_details_label(prop_uri)
                label = QLabel(f"{label_text}:")
                label.setStyleSheet("font-weight: bold;")
                label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                grid.addWidget(label, row, 0)

                # Value label
                value_label = QLabel("--")
                value_label.setWordWrap(True)
                value_label.setTextInteractionFlags(
                    Qt.TextInteractionFlag.TextSelectableByMouse
                )
                grid.addWidget(value_label, row, 1)

                # Store reference
                self._value_labels[prop_uri] = value_label

            # Make value column stretch
            grid.setColumnStretch(1, 1)

        main_layout.addWidget(frame)

    def update_details(self, data: Dict[str, Any]):
        """
        Update the details panel with entity data.

        Args:
            data: Dictionary of property_uri -> value
        """
        for prop_uri, label in self._value_labels.items():
            value = data.get(prop_uri, "")
            display_value = self._format_value(value)
            label.setText(display_value)

        self.logger.debug(f"Updated details panel with {len(data)} properties")

    def clear(self):
        """Clear all values to placeholders."""
        for label in self._value_labels.values():
            label.setText("--")

    def _format_value(self, value: Any) -> str:
        """
        Format a value for display.

        Handles URIs, measurements, and other value types.

        Args:
            value: Value to format

        Returns:
            Formatted string for display
        """
        if value is None or value == "":
            return "--"

        # Handle URI values (extract and format local name)
        if isinstance(value, str):
            if value.startswith('http://') or value.startswith('https://'):
                if '#' in value:
                    local_name = value.split('#')[-1]
                elif '/' in value:
                    local_name = value.split('/')[-1]
                else:
                    local_name = value
                # Format for readability
                return self._format_local_name(local_name)
            return str(value)

        # Handle measurement dictionaries
        if isinstance(value, dict):
            if 'value' in value:
                val = value['value']
                unit = value.get('unit', '')
                if unit:
                    # Extract unit symbol from URI if needed
                    if ':' in unit:
                        unit = unit.split(':')[-1]
                    elif '#' in unit:
                        unit = unit.split('#')[-1]
                    return f"{val} {unit}"
                return str(val)

            # Generic dict - show key:value pairs
            return ", ".join(f"{k}: {v}" for k, v in value.items())

        # Handle lists
        if isinstance(value, (list, tuple)):
            return ", ".join(self._format_value(v) for v in value)

        return str(value)

    def _format_local_name(self, local_name: str) -> str:
        """
        Format a URI local name for human-readable display.

        Handles patterns like:
        - "SS316_A356" -> "SS316 A356"
        - "CylindricalShape" -> "Cylindrical Shape"
        - "LatticeStructure" -> "Lattice Structure"

        Args:
            local_name: Local name from URI

        Returns:
            Formatted display string
        """
        # Replace underscores with spaces
        result = local_name.replace('_', ' ')

        # Insert spaces before capitals in CamelCase (but not for consecutive caps like "SS316")
        # Pattern: lowercase followed by uppercase, or uppercase followed by uppercase+lowercase
        result = re.sub(r'([a-z])([A-Z])', r'\1 \2', result)
        result = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', result)

        return result

    def set_properties(self, properties: List[str]):
        """
        Dynamically set which properties to display.

        This recreates the UI with new properties. Use sparingly
        as it clears all current values.

        Args:
            properties: List of property URIs to display
        """
        # Update config
        self.config.details_properties = properties

        # Clear existing labels
        self._value_labels.clear()

        # Remove existing layout
        old_layout = self.layout()
        if old_layout:
            # Clear widgets
            while old_layout.count():
                child = old_layout.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()

        # Rebuild UI
        self._setup_ui()
