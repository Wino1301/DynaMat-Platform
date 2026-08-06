"""Bounds landing page — versioned-card table + entry to a new derivation.

The first page of the bounds-derivation activity: a per-material table of
every versioned card discovered under ``calibration/<slug>/bounds/``
(live, superseded, and deprecated alike — the chain is the point), plus
the New Derivation action that enters the derivation pages.

Ontology Terms
--------------
Rendered from :class:`~dynamat.ontology.query.bounds_card_index.BoundsCardSummary`
fields — see that module for the property-level mapping.

Related Modules
---------------
- :mod:`dynamat.ontology.query.bounds_card_index` — the discovery layer
  this table is a view of.
- :mod:`..calibration_hub` — hosts this page beside the calibration
  wizard.
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

logger = logging.getLogger(__name__)


class BoundsLandingPage(QWidget):
    """Card table + New action for one material.

    Signals
    -------
    new_derivation_requested : (str, str)
        ``(material_uri, material_name)`` — the hub advances into the
        derivation pages.
    """

    new_derivation_requested = pyqtSignal(str, str)

    def __init__(self, ontology_manager, parent=None):
        super().__init__(parent)
        self._om = ontology_manager
        self._materials: list[tuple[str, str]] = []  # (uri, label)

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Material:"))
        self._material_combo = QComboBox()
        self._material_combo.currentIndexChanged.connect(self._refresh_table)
        top.addWidget(self._material_combo, stretch=1)
        self._new_btn = QPushButton("New Derivation…")
        self._new_btn.clicked.connect(self._on_new)
        top.addWidget(self._new_btn)
        layout.addLayout(top)

        self._table = QTableWidget(0, 7)
        self._table.setHorizontalHeaderLabels([
            "Card", "Model", "Status", "ε̇_ref (1/s)", "T*_ref",
            "Rate span (1/s)", "Corridors",
        ])
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self._table, stretch=1)

        self._status = QLabel("")
        layout.addWidget(self._status)

        self._populate_materials()

    # ------------------------------------------------------------------

    def _populate_materials(self) -> None:
        """Fill the combo from ``dyn:Material`` individuals.

        Same query the DQV setup page uses
        (``domain_queries.get_instances_of_class`` with subclasses) — the
        manager-level ``get_all_individuals`` misses subclass-typed
        materials (A356 is typed ``dyn:AluminiumAlloy``).
        """
        try:
            # Full URI, not prefixed — get_instances_of_class does no
            # prefix resolution (same convention as the DQV page's
            # MATERIAL_URI constant).
            instances = self._om.domain_queries.get_instances_of_class(
                "https://dynamat.utep.edu/ontology#Material",
                include_subclasses=True,
            )
        except Exception as e:
            logger.warning("Bounds landing: material query failed: %s", e)
            instances = []
        self._materials = sorted(
            (
                (inst["uri"],
                 inst.get("label") or inst.get("name")
                 or inst["uri"].rsplit("#", 1)[-1])
                for inst in instances
            ),
            key=lambda t: t[1].lower(),
        )
        self._material_combo.clear()
        for uri, label in self._materials:
            self._material_combo.addItem(label, uri)

    def _refresh_table(self) -> None:
        from dynamat.config import config
        from dynamat.ontology.query.bounds_card_index import list_bounds_cards
        from dynamat.ontology.query.calibration_browse_queries import (
            _material_slug,
        )

        uri = self._material_combo.currentData()
        label = self._material_combo.currentText()
        self._table.setRowCount(0)
        if not uri:
            return
        cards = list_bounds_cards(
            config.calibration_roots(), _material_slug(label), uri,
        )
        for c in cards:
            row = self._table.rowCount()
            self._table.insertRow(row)
            status = ("superseded" if c.superseded_by
                      else "deprecated" if c.is_deprecated else "live")
            corridors = "  ".join(
                f"{k.replace('has', '')}[{lo:g},{hi:g}]"
                for k, (lo, hi) in sorted(c.bounds.items())
            )
            span = c.derivation_ranges.get("strain_rate")
            vals = [
                c.card_uri.rsplit("#", 1)[-1],
                c.model_family,
                status,
                f"{c.edot_ref:g}" if c.edot_ref is not None else "—",
                (f"{c.surface_tstar_ref:g}"
                 if c.surface_tstar_ref is not None else "—"),
                f"[{span[0]:g}, {span[1]:g}]" if span else "—",
                corridors,
            ]
            for col, text in enumerate(vals):
                self._table.setItem(row, col, QTableWidgetItem(text))
        self._table.resizeColumnsToContents()
        self._status.setText(
            f"{len(cards)} card(s) — new runs consume the newest live card; "
            "legacy hand-authored cards (not listed) serve materials "
            "without a derivation."
        )

    def _on_new(self) -> None:
        uri = self._material_combo.currentData()
        if uri:
            self.new_derivation_requested.emit(
                uri, self._material_combo.currentText())

    def refresh(self) -> None:
        """Re-scan the folders (hub calls this on activation and return)."""
        self._refresh_table()
