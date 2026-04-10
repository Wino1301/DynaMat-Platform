"""Reusable DQV Quality-Assessment Label Gate Widget.

Ontology-driven widget that queries ``skos:Concept`` individuals used as
``oa:hasBody`` targets on ``dqv:QualityCertificate`` BNodes.  Presents
fitness labels (positive validations) and diagnostic flags (warnings) in
two collapsible groups.  Each label can be set to Required, Excluded, or
ignored.

The resulting criteria dict is directly consumable by
``CalibrationExperimentLoader.load(quality_assessment_criteria=…)``.

Usage::

    gate = AssessmentGateWidget(ontology_manager)
    gate.criteria_changed.connect(on_criteria_changed)

    # Read current gates
    criteria = gate.get_criteria()
    # → {"https://…#ValidForPlasticFlow": True,
    #    "https://…#BarrelingDetected": False}

    # Restore previously saved gates
    gate.set_criteria(criteria)
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QTreeWidget, QTreeWidgetItem,
    QComboBox, QHeaderView, QSizePolicy,
)
from PyQt6.QtCore import Qt, pyqtSignal

logger = logging.getLogger(__name__)

# Gate options shown in the combo box
_GATE_IGNORE = "—"
_GATE_REQUIRED = "Required"
_GATE_EXCLUDED = "Excluded"
_GATE_OPTIONS = [_GATE_IGNORE, _GATE_REQUIRED, _GATE_EXCLUDED]

# URI local-name prefixes that identify fitness (positive) labels.
# Everything else from the query is classified as a diagnostic flag.
_FITNESS_PREFIXES = ("Valid", "HighConfidence", "Consistent", "Internally")


class AssessmentGateWidget(QWidget):
    """Ontology-driven quality-assessment label gate editor.

    Signals:
        criteria_changed(dict): Emitted whenever a gate changes.
            Payload maps label URI to ``True`` (required) or ``False``
            (excluded).  Labels set to "—" are omitted.
    """

    criteria_changed = pyqtSignal(dict)

    def __init__(
        self,
        ontology_manager,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._om = ontology_manager
        # uri -> {item, gate_combo}
        self._label_rows: Dict[str, Dict[str, Any]] = {}
        self._setup_ui()
        self._populate_from_ontology()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Label", "Gate"])
        self._tree.setColumnCount(2)
        self._tree.setRootIsDecorated(True)
        self._tree.setAnimated(True)

        # Let the outer scroll area handle scrolling — tree expands to content
        self._tree.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._tree.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self._tree.itemExpanded.connect(lambda _: self._update_tree_height())
        self._tree.itemCollapsed.connect(lambda _: self._update_tree_height())

        header = self._tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(1, 90)

        layout.addWidget(self._tree)

    # ------------------------------------------------------------------
    # Ontology query
    # ------------------------------------------------------------------

    def _query_labels(self) -> List[Dict[str, str]]:
        """Query all skos:Concept individuals in the dyn: namespace."""
        query = """
        SELECT ?concept ?label ?comment WHERE {
            ?concept a skos:Concept .
            ?concept skos:prefLabel ?label .
            OPTIONAL { ?concept rdfs:comment ?comment }
        }
        ORDER BY ?label
        """
        try:
            rows = self._om.sparql_executor.execute_query(query)
        except Exception as e:
            logger.error(f"Failed to query skos:Concept individuals: {e}")
            return []

        dyn_ns = str(self._om.namespace_manager.DYN)
        labels: List[Dict[str, str]] = []
        for row in rows:
            uri = str(row["concept"])
            # Only include concepts from the dyn: namespace
            if not uri.startswith(dyn_ns):
                continue
            labels.append({
                "uri": uri,
                "local": uri[len(dyn_ns):],
                "label": str(row["label"]),
                "comment": str(row.get("comment") or ""),
            })
        return labels

    @staticmethod
    def _is_fitness(local_name: str) -> bool:
        """Check whether a URI local name belongs to the fitness group."""
        return local_name.startswith(_FITNESS_PREFIXES)

    # ------------------------------------------------------------------
    # Tree population
    # ------------------------------------------------------------------

    def _populate_from_ontology(self) -> None:
        self._tree.clear()
        self._label_rows.clear()

        labels = self._query_labels()
        if not labels:
            placeholder = QTreeWidgetItem(self._tree, ["No assessment labels found"])
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            return

        fitness = [l for l in labels if self._is_fitness(l["local"])]
        diagnostic = [l for l in labels if not self._is_fitness(l["local"])]

        if fitness:
            self._add_group("Fitness Labels", fitness)
        if diagnostic:
            self._add_group("Diagnostic Flags", diagnostic)
        self._update_tree_height()

    def _update_tree_height(self) -> None:
        """Resize tree to fit visible content so outer scroll area scrolls."""
        row_h = self._tree.sizeHintForRow(0) or 22
        header_h = self._tree.header().height()
        count = 0
        for i in range(self._tree.topLevelItemCount()):
            top = self._tree.topLevelItem(i)
            count += 1  # group header
            if top.isExpanded():
                count += top.childCount()
        self._tree.setFixedHeight(header_h + row_h * count + 4)

    def _add_group(self, title: str, labels: List[Dict[str, str]]) -> None:
        group_item = QTreeWidgetItem(self._tree, [title])
        group_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        font = group_item.font(0)
        font.setBold(True)
        group_item.setFont(0, font)
        group_item.setExpanded(False)

        for label_info in labels:
            self._add_label_row(group_item, label_info)

    def _add_label_row(
        self, parent: QTreeWidgetItem, label_info: Dict[str, str]
    ) -> None:
        item = QTreeWidgetItem(parent)
        item.setText(0, label_info["label"])
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        item.setData(0, Qt.ItemDataRole.UserRole, label_info["uri"])

        if label_info["comment"]:
            item.setToolTip(0, label_info["comment"])

        gate_combo = QComboBox()
        gate_combo.addItems(_GATE_OPTIONS)
        gate_combo.setCurrentText(_GATE_IGNORE)
        gate_combo.currentTextChanged.connect(lambda _: self._emit_criteria())
        self._tree.setItemWidget(item, 1, gate_combo)

        self._label_rows[label_info["uri"]] = {
            "item": item,
            "gate_combo": gate_combo,
        }

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------

    def _emit_criteria(self) -> None:
        self.criteria_changed.emit(self.get_criteria())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_criteria(self) -> Dict[str, bool]:
        """Return assessment criteria for all non-ignored labels.

        Returns:
            Dict mapping label URI to ``True`` (required) or ``False``
            (excluded).  Labels set to "—" are omitted.
        """
        criteria: Dict[str, bool] = {}
        for uri, row in self._label_rows.items():
            gate = row["gate_combo"].currentText()
            if gate == _GATE_REQUIRED:
                criteria[uri] = True
            elif gate == _GATE_EXCLUDED:
                criteria[uri] = False
        return criteria

    def set_criteria(self, criteria: Dict[str, bool]) -> None:
        """Restore assessment criteria programmatically.

        Args:
            criteria: Dict mapping label URI to ``True``/``False``.
        """
        # Reset all to ignore first
        for uri, row in self._label_rows.items():
            row["gate_combo"].setCurrentText(_GATE_IGNORE)

        for uri, required in criteria.items():
            if uri not in self._label_rows:
                logger.warning(f"Assessment label URI not found: {uri}")
                continue
            row = self._label_rows[uri]
            row["gate_combo"].setCurrentText(
                _GATE_REQUIRED if required else _GATE_EXCLUDED
            )
            # Expand parent so active gates are visible
            parent = row["item"].parent()
            if parent:
                parent.setExpanded(True)

        self._emit_criteria()

    def clear_criteria(self) -> None:
        """Reset all labels to ignored."""
        self.set_criteria({})
