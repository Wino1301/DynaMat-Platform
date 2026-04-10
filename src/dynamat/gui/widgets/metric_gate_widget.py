"""Reusable DQV Metric Quality-Gate Widget.

Ontology-driven QTreeWidget that queries ``dqv:Metric`` individuals,
groups them by ``gui:hasFormGroup`` / ``gui:hasGroupOrder``, and lets
the user check individual metrics and set an operator + threshold for
each.  The resulting criteria dict is directly consumable by
``CalibrationExperimentLoader.load(quality_measurement_criteria=…)``.

Usage::

    gate = MetricGateWidget(ontology_manager)
    gate.criteria_changed.connect(on_criteria_changed)

    # Read current gates
    criteria = gate.get_criteria()
    # → {"https://…#Metric_FBC_Plateau": (">=", 0.80), …}

    # Restore previously saved gates
    gate.set_criteria(criteria)
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QTreeWidget, QTreeWidgetItem,
    QComboBox, QDoubleSpinBox, QSpinBox, QAbstractSpinBox,
    QHeaderView, QSizePolicy,
)
from PyQt6.QtCore import Qt, pyqtSignal

logger = logging.getLogger(__name__)

# Supported comparison operators (matches CalibrationExperimentLoader)
OPERATORS = [">=", "<=", ">", "<", "=="]


class MetricGateWidget(QWidget):
    """Ontology-driven quality-gate editor for DQV metrics.

    Signals:
        criteria_changed(dict): Emitted whenever a gate is checked,
            unchecked, or its operator/threshold changes.  Payload is
            the full criteria dict (same format as ``get_criteria()``).
    """

    criteria_changed = pyqtSignal(dict)

    def __init__(
        self,
        ontology_manager,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._om = ontology_manager
        # metric_uri -> {item, operator_combo, threshold_spin}
        self._metric_rows: Dict[str, Dict[str, Any]] = {}
        self._setup_ui()
        self._populate_from_ontology()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Metric", "Operator", "Threshold"])
        self._tree.setColumnCount(3)
        self._tree.setRootIsDecorated(True)
        self._tree.setAnimated(True)

        # Let the outer scroll area handle scrolling — tree expands to content
        self._tree.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._tree.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

        header = self._tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(1, 70)
        header.resizeSection(2, 90)

        self._tree.itemChanged.connect(self._on_item_changed)
        self._tree.itemExpanded.connect(lambda _: self._update_tree_height())
        self._tree.itemCollapsed.connect(lambda _: self._update_tree_height())

        layout.addWidget(self._tree)

    # ------------------------------------------------------------------
    # Ontology query
    # ------------------------------------------------------------------

    def _query_metrics(self) -> List[Dict[str, Any]]:
        """Query all dqv:Metric individuals with display metadata."""
        query = """
        SELECT ?metric ?label ?group ?groupOrder ?dataType ?comment WHERE {
            ?metric a dqv:Metric .
            ?metric skos:prefLabel ?label .
            OPTIONAL { ?metric gui:hasFormGroup ?group }
            OPTIONAL { ?metric gui:hasGroupOrder ?groupOrder }
            OPTIONAL { ?metric dqv:expectedDataType ?dataType }
            OPTIONAL { ?metric rdfs:comment ?comment }
        }
        ORDER BY ?groupOrder ?label
        """
        try:
            rows = self._om.sparql_executor.execute_query(query)
        except Exception as e:
            logger.error(f"Failed to query dqv:Metric individuals: {e}")
            return []

        metrics: List[Dict[str, Any]] = []
        for row in rows:
            dt = str(row.get("dataType", ""))
            is_integer = "integer" in dt.lower()
            metrics.append({
                "uri": str(row["metric"]),
                "label": str(row["label"]),
                "group": str(row.get("group") or "Other"),
                "group_order": int(row["groupOrder"]) if row.get("groupOrder") is not None else 99,
                "is_integer": is_integer,
                "comment": str(row.get("comment") or ""),
            })
        return metrics

    # ------------------------------------------------------------------
    # Tree population
    # ------------------------------------------------------------------

    def _populate_from_ontology(self) -> None:
        """Build the grouped tree from ontology metric individuals."""
        self._tree.blockSignals(True)
        self._tree.clear()
        self._metric_rows.clear()

        metrics = self._query_metrics()
        if not metrics:
            placeholder = QTreeWidgetItem(self._tree, ["No metrics found"])
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            self._tree.blockSignals(False)
            return

        # Group metrics by (group_order, group_name)
        groups: Dict[str, List[Dict[str, Any]]] = {}
        group_orders: Dict[str, int] = {}
        for m in metrics:
            g = m["group"]
            groups.setdefault(g, []).append(m)
            group_orders.setdefault(g, m["group_order"])

        sorted_groups = sorted(groups.keys(), key=lambda g: group_orders.get(g, 99))

        for group_name in sorted_groups:
            group_item = QTreeWidgetItem(self._tree, [group_name])
            group_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            font = group_item.font(0)
            font.setBold(True)
            group_item.setFont(0, font)
            group_item.setExpanded(False)

            for m in groups[group_name]:
                self._add_metric_row(group_item, m)

        self._tree.blockSignals(False)
        self._update_tree_height()

    def _update_tree_height(self) -> None:
        """Resize tree to fit visible content so outer scroll area scrolls."""
        row_h = self._tree.sizeHintForRow(0) or 22
        header_h = self._tree.header().height()
        count = 0
        it = self._tree.topLevelItemCount()
        for i in range(it):
            top = self._tree.topLevelItem(i)
            count += 1  # group header
            if top.isExpanded():
                count += top.childCount()
        self._tree.setFixedHeight(header_h + row_h * count + 4)

    def _add_metric_row(
        self, parent: QTreeWidgetItem, metric: Dict[str, Any]
    ) -> None:
        """Add a single checkable metric row under a group parent."""
        item = QTreeWidgetItem(parent)
        item.setText(0, metric["label"])
        item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsUserCheckable
            | Qt.ItemFlag.ItemIsSelectable
        )
        item.setCheckState(0, Qt.CheckState.Unchecked)
        item.setData(0, Qt.ItemDataRole.UserRole, metric["uri"])

        if metric["comment"]:
            item.setToolTip(0, metric["comment"])

        # Operator combo
        op_combo = QComboBox()
        op_combo.addItems(OPERATORS)
        op_combo.setCurrentText(">=")
        op_combo.setVisible(False)
        op_combo.currentTextChanged.connect(lambda _: self._emit_criteria())
        self._tree.setItemWidget(item, 1, op_combo)

        # Threshold spin box
        if metric["is_integer"]:
            spin = QSpinBox()
            spin.setRange(-9999, 9999)
            spin.setValue(0)
        else:
            spin = QDoubleSpinBox()
            spin.setRange(-9999.0, 9999.0)
            spin.setDecimals(3)
            spin.setSingleStep(0.01)
            spin.setValue(0.0)
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setVisible(False)
        spin.valueChanged.connect(lambda _: self._emit_criteria())
        self._tree.setItemWidget(item, 2, spin)

        self._metric_rows[metric["uri"]] = {
            "item": item,
            "operator_combo": op_combo,
            "threshold_spin": spin,
        }

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        """Toggle operator/threshold visibility when check state changes."""
        uri = item.data(0, Qt.ItemDataRole.UserRole)
        if uri is None or uri not in self._metric_rows:
            return

        row = self._metric_rows[uri]
        checked = item.checkState(0) == Qt.CheckState.Checked
        row["operator_combo"].setVisible(checked)
        row["threshold_spin"].setVisible(checked)
        self._emit_criteria()

    def _emit_criteria(self) -> None:
        self.criteria_changed.emit(self.get_criteria())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_criteria(self) -> Dict[str, Tuple[str, float]]:
        """Return quality-gate criteria for all checked metrics.

        Returns:
            Dict mapping metric URI to ``(operator, threshold)`` tuples.
            Only checked metrics are included.
        """
        criteria: Dict[str, Tuple[str, float]] = {}
        for uri, row in self._metric_rows.items():
            if row["item"].checkState(0) == Qt.CheckState.Checked:
                op = row["operator_combo"].currentText()
                val = row["threshold_spin"].value()
                criteria[uri] = (op, val)
        return criteria

    def set_criteria(self, criteria: Dict[str, Tuple[str, float]]) -> None:
        """Restore gate criteria programmatically.

        Args:
            criteria: Dict mapping metric URI to ``(operator, threshold)``.
        """
        self._tree.blockSignals(True)
        # Uncheck everything first
        for uri, row in self._metric_rows.items():
            row["item"].setCheckState(0, Qt.CheckState.Unchecked)
            row["operator_combo"].setVisible(False)
            row["threshold_spin"].setVisible(False)

        for uri, (op, val) in criteria.items():
            if uri not in self._metric_rows:
                logger.warning(f"Metric URI not found in tree: {uri}")
                continue
            row = self._metric_rows[uri]
            row["item"].setCheckState(0, Qt.CheckState.Checked)
            row["operator_combo"].setCurrentText(op)
            row["operator_combo"].setVisible(True)
            row["threshold_spin"].setValue(val)
            row["threshold_spin"].setVisible(True)

            # Expand parent group so checked items are visible
            parent = row["item"].parent()
            if parent:
                parent.setExpanded(True)

        self._tree.blockSignals(False)
        self._emit_criteria()

    def clear_criteria(self) -> None:
        """Uncheck all metrics and hide their controls."""
        self.set_criteria({})
