"""
Ontology-driven gate editor for DQV ``skos:Concept`` assessment labels.

Role
----
Renders every ``skos:Concept`` individual in the ``dyn:`` namespace as
a row in a tree, grouped into "Fitness Labels" (positive validations:
``Valid…``, ``HighConfidence…``, ``Consistent…``, ``Internally…``) and
"Diagnostic Flags" (everything else). Each row carries a Required /
Excluded / Ignore combo. The resulting criteria dict is consumed
directly by ``CalibrationExperimentLoader.load(quality_assessment_criteria=…)``.

Currently used by the strength-model calibration wizard; per the
widgets refactor plan it will move under
``analysis/shared/gates/`` in Phase 5 because future visualization
efforts also need to gate by quality-assessment labels.

Ontology Terms
--------------
- ``skos:Concept`` — class queried for assessment-label individuals
- ``oa:hasBody`` — property linking ``dqv:QualityCertificate`` BNodes
  to the concept individuals selected here
- ``dqv:QualityCertificate`` — annotation BNode the concept appears on
- ``skos:prefLabel`` — display label sourced from each concept

Related Modules
---------------
- :mod:`dynamat.ontology.query.calibration_experiment_loader` —
  consumer of :meth:`AssessmentGateWidget.get_criteria`
- :mod:`dynamat.gui.widgets.analysis.shared.gates.metric_gate_widget` —
  sibling gate editor for ``dqv:Metric`` thresholds
"""

import logging
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QHeaderView,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)


_GATE_IGNORE = "—"
_GATE_REQUIRED = "Required"
_GATE_EXCLUDED = "Excluded"
_GATE_OPTIONS = [_GATE_IGNORE, _GATE_REQUIRED, _GATE_EXCLUDED]

# URI local-name prefixes that classify a concept as a fitness label.
# Anything not matching these prefixes falls into the diagnostic group.
_FITNESS_PREFIXES = ("Valid", "HighConfidence", "Consistent", "Internally")


class AssessmentGateWidget(QWidget):
    """
    Tree-based gate editor for ``skos:Concept`` assessment labels.

    Builds two collapsible groups (fitness vs. diagnostic) populated
    from the loaded ontology. Each row shows the concept's
    ``skos:prefLabel`` plus a tri-state combo (Required / Excluded /
    Ignored). Combos default to Ignored. The widget emits
    :attr:`criteria_changed` whenever any combo flips, with a payload
    suitable for direct hand-off to
    ``CalibrationExperimentLoader.load(quality_assessment_criteria=…)``.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology used to query ``skos:Concept`` individuals via
        ``sparql_executor.execute_query``.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    criteria_changed : pyqtSignal[dict]
        Emitted with the result of :meth:`get_criteria` whenever a gate
        is flipped. Labels at "—" are absent from the payload.

    See Also
    --------
    MetricGateWidget : Sibling editor that gates ``dqv:Metric`` values
        with operator + threshold (rather than required/excluded).

    Examples
    --------
    >>> gate = AssessmentGateWidget(ontology_manager)  # doctest: +SKIP
    >>> gate.criteria_changed.connect(handler)         # doctest: +SKIP
    >>> gate.set_criteria({                            # doctest: +SKIP
    ...     "https://dynamat.utep.edu/ontology#ValidForPlasticFlow": True,
    ...     "https://dynamat.utep.edu/ontology#BarrelingDetected": False,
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
        # uri -> {"item": QTreeWidgetItem, "gate_combo": QComboBox}
        self._label_rows: Dict[str, Dict[str, Any]] = {}
        self._setup_ui()
        self._populate_from_ontology()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the two-column tree (Label | Gate)."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Label", "Gate"])
        self._tree.setColumnCount(2)
        self._tree.setRootIsDecorated(True)
        self._tree.setAnimated(True)

        # Tree expands to its content; outer scroll area handles overflow.
        self._tree.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._tree.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum
        )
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
        """
        Return every ``skos:Concept`` individual in the ``dyn:`` namespace.

        Returns
        -------
        list of dict
            One entry per concept with keys ``uri``, ``local`` (URI
            local-name), ``label`` (``skos:prefLabel``), ``comment``
            (``rdfs:comment`` or empty string).
        """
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
        except Exception as exc:
            logger.error(f"Failed to query skos:Concept individuals: {exc}")
            return []

        dyn_ns = str(self._om.namespace_manager.DYN)
        labels: List[Dict[str, str]] = []
        for row in rows:
            uri = str(row["concept"])
            if not uri.startswith(dyn_ns):
                continue
            labels.append(
                {
                    "uri": uri,
                    "local": uri[len(dyn_ns):],
                    "label": str(row["label"]),
                    "comment": str(row.get("comment") or ""),
                }
            )
        return labels

    @staticmethod
    def _is_fitness(local_name: str) -> bool:
        """Return ``True`` when a URI local-name belongs in the fitness group."""
        return local_name.startswith(_FITNESS_PREFIXES)

    # ------------------------------------------------------------------
    # Tree population
    # ------------------------------------------------------------------

    def _populate_from_ontology(self) -> None:
        """Re-build the tree from the current ontology query."""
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
        """
        Resize the tree to fit currently visible content.

        The widget intentionally suppresses its own scrollbar
        (:meth:`_setup_ui` sets ``ScrollBarAlwaysOff``) so the
        embedding scroll area can scroll past every gate editor at
        once. Recomputed whenever a group expands or collapses.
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

    def _add_group(self, title: str, labels: List[Dict[str, str]]) -> None:
        """Add one bold collapsible group with one label row per entry."""
        group_item = QTreeWidgetItem(self._tree, [title])
        group_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        font = group_item.font(0)
        font.setBold(True)
        group_item.setFont(0, font)
        group_item.setExpanded(False)

        for label_info in labels:
            self._add_label_row(group_item, label_info)

    def _add_label_row(
        self,
        parent: QTreeWidgetItem,
        label_info: Dict[str, str],
    ) -> None:
        """Add one ``skos:Concept`` row under ``parent`` with a gate combo."""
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
        """Emit :attr:`criteria_changed` with the current criteria dict."""
        self.criteria_changed.emit(self.get_criteria())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_criteria(self) -> Dict[str, bool]:
        """
        Return the active criteria dict, omitting Ignored gates.

        Returns
        -------
        dict
            Mapping of ``skos:Concept`` URI to ``True`` (Required) or
            ``False`` (Excluded). Labels currently set to "—" are not
            included in the dict.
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
        """
        Restore criteria programmatically (e.g. from saved settings).

        URIs not present in the tree (stale or out-of-namespace) are
        logged at warning level and ignored. Parents of any non-Ignored
        gate are auto-expanded so the user immediately sees what was
        applied.

        Parameters
        ----------
        criteria : dict
            Mapping of ``skos:Concept`` URI to ``True`` (Required) or
            ``False`` (Excluded).
        """
        for _, row in self._label_rows.items():
            row["gate_combo"].setCurrentText(_GATE_IGNORE)

        for uri, required in criteria.items():
            if uri not in self._label_rows:
                logger.warning(f"Assessment label URI not found: {uri}")
                continue
            row = self._label_rows[uri]
            row["gate_combo"].setCurrentText(
                _GATE_REQUIRED if required else _GATE_EXCLUDED
            )
            parent = row["item"].parent()
            if parent:
                parent.setExpanded(True)

        self._emit_criteria()

    def clear_criteria(self) -> None:
        """Reset every gate to Ignored."""
        self.set_criteria({})
