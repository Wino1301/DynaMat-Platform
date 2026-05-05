"""
Ontology-driven gate editor for ``dqv:Metric`` thresholds.

Role
----
Renders every ``dqv:Metric`` individual as a checkable row in a tree,
grouped by ``gui:hasFormGroup`` (with ``gui:hasGroupOrder`` controlling
section ordering). When a metric is checked the user picks an operator
(``>=``, ``<=``, ``>``, ``<``, ``==``) and a numeric threshold; the
resulting criteria dict feeds straight into
``CalibrationExperimentLoader.load(quality_measurement_criteria=…)``.

Currently used by the strength-model calibration wizard; per the
widgets refactor plan it will move under
``analysis/shared/gates/`` in Phase 5 because future visualization
efforts also need to gate by metric values.

Ontology Terms
--------------
- ``dqv:Metric`` — class queried for metric individuals
- ``skos:prefLabel`` — display label for each metric
- ``gui:hasFormGroup`` / ``gui:hasGroupOrder`` — drive the tree
  grouping and section ordering
- ``dqv:expectedDataType`` — used to choose ``QSpinBox`` vs
  ``QDoubleSpinBox`` for the threshold widget

Related Modules
---------------
- :mod:`dynamat.ontology.query.calibration_experiment_loader` —
  consumer of :meth:`MetricGateWidget.get_criteria`
- :mod:`dynamat.gui.widgets.analysis.shared.gates.assessment_gate_widget` —
  sibling gate editor for ``skos:Concept`` assessment labels
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QHeaderView,
    QSizePolicy,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)


OPERATORS = [">=", "<=", ">", "<", "=="]
"""Comparison operators offered in the per-row combo. Must mirror the
operators recognised by ``CalibrationExperimentLoader``."""


class MetricGateWidget(QWidget):
    """
    Tree-based gate editor for ``dqv:Metric`` quality thresholds.

    Builds one collapsible group per distinct ``gui:hasFormGroup`` with
    one row per metric. Rows are checkable; checking a row exposes its
    operator combo and threshold spin box. Type of the spin box
    (``QSpinBox`` vs ``QDoubleSpinBox``) is chosen from each metric's
    ``dqv:expectedDataType``.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology used to query ``dqv:Metric`` individuals via
        ``sparql_executor.execute_query``.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    criteria_changed : pyqtSignal[dict]
        Emitted with the result of :meth:`get_criteria` whenever a
        metric is checked, unchecked, its operator changed, or its
        threshold changed.

    See Also
    --------
    AssessmentGateWidget : Sibling editor that gates ``skos:Concept``
        labels with required / excluded semantics.

    Examples
    --------
    >>> gate = MetricGateWidget(ontology_manager)              # doctest: +SKIP
    >>> gate.criteria_changed.connect(handler)                 # doctest: +SKIP
    >>> gate.set_criteria({                                    # doctest: +SKIP
    ...     "https://dynamat.utep.edu/ontology#Metric_FBC_Plateau": (">=", 0.80),
    ... })
    """

    criteria_changed = pyqtSignal(dict)

    def __init__(
        self,
        ontology_manager,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._om = ontology_manager
        # metric_uri -> {"item": QTreeWidgetItem,
        #                "operator_combo": QComboBox,
        #                "threshold_spin": QSpinBox | QDoubleSpinBox}
        self._metric_rows: Dict[str, Dict[str, Any]] = {}
        self._setup_ui()
        self._populate_from_ontology()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the three-column tree (Metric | Operator | Threshold)."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Metric", "Operator", "Threshold"])
        self._tree.setColumnCount(3)
        self._tree.setRootIsDecorated(True)
        self._tree.setAnimated(True)

        # Tree expands to its content; outer scroll area handles overflow.
        self._tree.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._tree.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum
        )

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
        """
        Return every ``dqv:Metric`` individual with display metadata.

        Returns
        -------
        list of dict
            One entry per metric with keys ``uri``, ``label``,
            ``group``, ``group_order`` (default ``99`` when
            ``gui:hasGroupOrder`` is absent), ``is_integer`` (derived
            from ``dqv:expectedDataType``), ``comment``.
        """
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
        except Exception as exc:
            logger.error(f"Failed to query dqv:Metric individuals: {exc}")
            return []

        metrics: List[Dict[str, Any]] = []
        for row in rows:
            dt = str(row.get("dataType", ""))
            is_integer = "integer" in dt.lower()
            metrics.append(
                {
                    "uri": str(row["metric"]),
                    "label": str(row["label"]),
                    "group": str(row.get("group") or "Other"),
                    "group_order": (
                        int(row["groupOrder"])
                        if row.get("groupOrder") is not None
                        else 99
                    ),
                    "is_integer": is_integer,
                    "comment": str(row.get("comment") or ""),
                }
            )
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

        # Bucket metrics by group, preserving the first-seen group_order
        # so the section order is stable.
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
        """
        Resize the tree to fit currently visible content.

        The widget suppresses its own scrollbar so the embedding scroll
        area can show every gate editor at once. Recomputed whenever a
        group expands or collapses.
        """
        row_h = self._tree.sizeHintForRow(0) or 22
        header_h = self._tree.header().height()
        count = 0
        for i in range(self._tree.topLevelItemCount()):
            top = self._tree.topLevelItem(i)
            count += 1  # group header
            if top.isExpanded():
                count += top.childCount()
        self._tree.setFixedHeight(header_h + row_h * count + 4)

    def _add_metric_row(
        self,
        parent: QTreeWidgetItem,
        metric: Dict[str, Any],
    ) -> None:
        """
        Add a single checkable metric row under ``parent``.

        Parameters
        ----------
        parent : QTreeWidgetItem
            Group header to attach the new row to.
        metric : dict
            Row metadata as returned by :meth:`_query_metrics`. The
            ``is_integer`` flag selects between ``QSpinBox`` and
            ``QDoubleSpinBox`` for the threshold widget.
        """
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

        op_combo = QComboBox()
        op_combo.addItems(OPERATORS)
        op_combo.setCurrentText(">=")
        op_combo.setVisible(False)
        op_combo.currentTextChanged.connect(lambda _: self._emit_criteria())
        self._tree.setItemWidget(item, 1, op_combo)

        if metric["is_integer"]:
            spin: QAbstractSpinBox = QSpinBox()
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
        """
        Toggle operator/threshold visibility on check-state changes.

        Parameters
        ----------
        item : QTreeWidgetItem
            The row whose check state flipped.
        column : int
            The column that changed (unused; check state always lives
            on column 0).
        """
        uri = item.data(0, Qt.ItemDataRole.UserRole)
        if uri is None or uri not in self._metric_rows:
            return

        row = self._metric_rows[uri]
        checked = item.checkState(0) == Qt.CheckState.Checked
        row["operator_combo"].setVisible(checked)
        row["threshold_spin"].setVisible(checked)
        self._emit_criteria()

    def _emit_criteria(self) -> None:
        """Emit :attr:`criteria_changed` with the current criteria dict."""
        self.criteria_changed.emit(self.get_criteria())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_criteria(self) -> Dict[str, Tuple[str, float]]:
        """
        Return the active threshold criteria.

        Returns
        -------
        dict
            Mapping of ``dqv:Metric`` URI to
            ``(operator, threshold)``. Only checked rows are included.
        """
        criteria: Dict[str, Tuple[str, float]] = {}
        for uri, row in self._metric_rows.items():
            if row["item"].checkState(0) == Qt.CheckState.Checked:
                op = row["operator_combo"].currentText()
                val = row["threshold_spin"].value()
                criteria[uri] = (op, val)
        return criteria

    def set_criteria(self, criteria: Dict[str, Tuple[str, float]]) -> None:
        """
        Restore gate criteria programmatically.

        URIs not present in the tree (stale or out-of-namespace) are
        logged at warning level and ignored. Parent groups of any
        checked row are auto-expanded so applied gates are visible.

        Parameters
        ----------
        criteria : dict
            Mapping of ``dqv:Metric`` URI to ``(operator, threshold)``.
        """
        self._tree.blockSignals(True)
        for _, row in self._metric_rows.items():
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

            parent = row["item"].parent()
            if parent:
                parent.setExpanded(True)

        self._tree.blockSignals(False)
        self._emit_criteria()

    def clear_criteria(self) -> None:
        """Uncheck every metric and hide its controls."""
        self.set_criteria({})
