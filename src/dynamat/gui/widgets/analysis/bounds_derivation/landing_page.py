"""Bounds landing page — versioned-card table + entry to a new derivation.

Role
----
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
- :mod:`dynamat.gui.main_window` — hosts the owning
  :class:`~.BoundsDerivationWidget` as the ribbon's
  Calibration ▸ Material Bounds activity.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QTextEdit,
    QVBoxLayout, QWidget,
)

from ....sync_ui import push_saved_paths

logger = logging.getLogger(__name__)


class BoundsLandingPage(QWidget):
    """Card table + New / View / Revise / Delete actions for one material.

    Signals
    -------
    new_derivation_requested : (str, str)
        ``(material_uri, material_name)`` — the host advances into a
        fresh derivation wizard.
    revise_requested : (object,)
        The selected :class:`BoundsCardSummary` — the host opens a
        derivation wizard seeded from that card's folder record (cards
        are immutable; a revision exports a superseding successor).
    """

    new_derivation_requested = pyqtSignal(str, str)
    revise_requested = pyqtSignal(object)

    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self._om = ontology_manager
        self._main_window = main_window
        self._materials: list[tuple[str, str]] = []  # (uri, label)
        # Card summaries parallel to table rows (valid while sorting
        # stays disabled — same convention as the run-browser tables).
        self._cards: list = []

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Material:"))
        self._material_combo = QComboBox()
        self._material_combo.currentIndexChanged.connect(self._refresh_table)
        top.addWidget(self._material_combo, stretch=1)
        self._new_btn = QPushButton("New Derivation…")
        self._new_btn.clicked.connect(self._on_new)
        top.addWidget(self._new_btn)
        self._view_btn = QPushButton("View Details…")
        self._view_btn.setToolTip(
            "Show the selected card's full derivation record — fitted "
            "θ ± σ, corridors, window settings, test manifest."
        )
        self._view_btn.setEnabled(False)
        self._view_btn.clicked.connect(self._on_view)
        top.addWidget(self._view_btn)
        self._revise_btn = QPushButton("Revise…")
        self._revise_btn.setToolTip(
            "Open a new derivation seeded from the selected card "
            "(filters, window, exclusions, references, bootstrap "
            "settings).  Cards are immutable — exporting writes a "
            "successor that supersedes this one."
        )
        self._revise_btn.setEnabled(False)
        self._revise_btn.clicked.connect(self._on_revise)
        top.addWidget(self._revise_btn)
        self._delete_btn = QPushButton("Delete…")
        self._delete_btn.setToolTip(
            "Permanently delete the selected card's derivation folder.  "
            "Blocked while any calibration run links the card as its "
            "bounds (dyn:usedJCBounds / dyn:usedZABounds) — a consumed "
            "card is superseded or deprecated, never deleted."
        )
        self._delete_btn.setEnabled(False)
        self._delete_btn.clicked.connect(self._on_delete)
        top.addWidget(self._delete_btn)
        layout.addLayout(top)

        self._table = QTableWidget(0, 7)
        self._table.setHorizontalHeaderLabels([
            "Card", "Model", "Status", "ε̇_ref (1/s)", "T*_ref",
            "Rate span (1/s)", "Corridors",
        ])
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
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
        self._cards = []
        self._on_selection_changed()
        if not uri:
            return
        cards = list_bounds_cards(
            config.calibration_roots(), _material_slug(label), uri,
        )
        self._cards = cards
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

    # ------------------------------------------------------------------
    # Card selection → View / Revise
    # ------------------------------------------------------------------

    def _selected_card(self):
        """The :class:`BoundsCardSummary` of the selected row, or ``None``."""
        row = self._table.currentRow()
        if 0 <= row < len(self._cards):
            return self._cards[row]
        return None

    def _on_selection_changed(self) -> None:
        has_card = self._selected_card() is not None
        self._view_btn.setEnabled(has_card)
        self._revise_btn.setEnabled(has_card)
        self._delete_btn.setEnabled(has_card)

    def _on_revise(self) -> None:
        card = self._selected_card()
        if card is not None:
            self.revise_requested.emit(card)

    def _on_delete(self) -> None:
        """Permanently delete the selected card's derivation folder.

        Blocked while any run links the card — past runs' bounds links
        must resolve forever, so a consumed card is superseded or
        deprecated instead (the versioning chain exists precisely so
        deletion is never the answer for a card in use).  A card that
        another card's ``dyn:supersededBy`` points at is deletable but
        the confirm dialog says the pointer will dangle.  The deletion
        is committed + pushed to the hub in the same fail-soft way as
        an export (:func:`push_saved_paths` stages removals too).
        """
        card = self._selected_card()
        if card is None:
            return
        from dynamat.config import config
        from dynamat.gui.parsers import rdf_core
        from dynamat.ontology.query.bounds_card_index import (
            runs_referencing_card,
        )

        folder = Path(card.folder)
        # Slug from the on-disk layout (<root>/<slug>/bounds/<folder>) —
        # authoritative, no display-name slugging needed.
        slug = folder.parent.parent.name
        card_local = card.card_uri.rsplit("#", 1)[-1]

        referrers = runs_referencing_card(
            config.calibration_roots(), slug, card.card_uri,
        )
        if referrers:
            names = "\n".join(f"  • {r}" for r in referrers)
            QMessageBox.critical(
                self, "Delete Blocked — Runs Depend On This Card",
                f"{card_local} cannot be deleted because calibration "
                f"run(s) link it as their bounds card:\n\n{names}\n\n"
                "Past runs' bounds links must keep resolving — mark the "
                "card deprecated (or supersede it with a new derivation) "
                "instead.",
            )
            return

        dangling = [
            c.card_uri.rsplit("#", 1)[-1] for c in self._cards
            if c.superseded_by == card.card_uri
        ]
        chain_note = ""
        if dangling:
            chain_note = (
                "\n\nNote: " + ", ".join(dangling) + " record(s) this "
                "card as their successor (dyn:supersededBy) — that "
                "pointer will dangle."
            )
        reply = QMessageBox.question(
            self, "Confirm Delete Bounds Card",
            f"Permanently delete {card_local}?\n\n"
            f"Folder: {folder}\n\n"
            "The card, its derivation activity, and the numeric record "
            "are removed, and the deletion is pushed to the hub. "
            f"This cannot be undone.{chain_note}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            rdf_core.safe_delete_path(folder)
        except Exception as e:
            logger.error("Failed to delete bounds card %s: %s",
                         folder, e, exc_info=True)
            QMessageBox.critical(
                self, "Delete Failed",
                f"Could not delete {card_local}: {e}",
            )
            return

        push_saved_paths(
            self._main_window,
            f"calibration: delete bounds {folder.name}",
            [folder],
        )
        logger.info("Deleted bounds card %s (%s)", card.card_uri, folder)
        self._refresh_table()
        self._status.setText(
            f"Deleted {card_local} — deletion pushed to the hub."
        )

    def _on_view(self) -> None:
        """Open a read-only dialog with the card's full derivation record."""
        card = self._selected_card()
        if card is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(card.card_uri.rsplit("#", 1)[-1])
        dialog.resize(640, 560)
        v = QVBoxLayout(dialog)
        text = QTextEdit()
        text.setReadOnly(True)
        font = QFont("Consolas", 9)
        font.setStyleHint(QFont.StyleHint.Monospace)
        text.setFont(font)
        text.setPlainText(self._format_card_details(card))
        v.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        v.addWidget(buttons)
        dialog.exec()

    @staticmethod
    def _format_card_details(card) -> str:
        """Render one card + its derivation JSON as plain text.

        The JSON is the writer's numeric record (fitted θ ± σ, proposal
        settings, window, manifest); a card whose folder lost it — or a
        hand-planted folder — degrades to the TTL-derived summary alone.
        """
        status = ("superseded by " + card.superseded_by.rsplit("#", 1)[-1]
                  if card.superseded_by
                  else "deprecated" if card.is_deprecated else "live")
        lines = [
            f"Card:       {card.card_uri}",
            f"Folder:     {card.folder}",
            f"Model:      {card.model_family}",
            f"Status:     {status}",
            f"Material:   {card.target_material_uri}",
            f"ε̇_ref:      {card.edot_ref:g} /s" if card.edot_ref is not None
            else "ε̇_ref:      —",
            f"T*_ref:     {card.surface_tstar_ref:g}"
            if card.surface_tstar_ref is not None else "T*_ref:     —",
            "",
            "Corridors:",
        ]
        for prop, (lo, hi) in sorted(card.bounds.items()):
            lines.append(f"  {prop.replace('has', ''):<28} "
                         f"[{lo:g}, {hi:g}]")
        if card.provenance_flags:
            lines.append("")
            lines.append("Provenance flags: " + ", ".join(
                f"{k}={v}" for k, v in sorted(card.provenance_flags.items())))
        if card.derivation_ranges:
            lines.append("")
            lines.append("Derivation envelope:")
            for axis, (lo, hi) in sorted(card.derivation_ranges.items()):
                lines.append(f"  {axis:<12} [{lo:g}, {hi:g}]")

        record: dict = {}
        try:
            json_files = sorted(
                Path(card.folder).glob("*_derivation_card.json"))
            if json_files:
                record = json.loads(
                    json_files[0].read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Card details: JSON unreadable in %s: %s",
                           card.folder, e)
        if record:
            lines += ["", "— Derivation record —"]
            fitted = record.get("fitted_params") or {}
            boot = record.get("sigma_bootstrap") or {}
            jac = record.get("sigma_jacobian") or {}
            for name, value in fitted.items():
                sig = boot.get(name) or jac.get(name)
                lines.append(
                    f"  {name:>4} = {value:.6g}"
                    + (f"  ± {sig:.4g}" if sig else "")
                    + ("  (held)" if name in (record.get("fixed_params")
                                              or {}) else "")
                )
            lines.append(
                f"  RMS {record.get('rms_residual', float('nan')):.2f} MPa"
                f" over {record.get('n_tests', '?')} tests"
                f" ({record.get('n_effective', '?')} points)")
            lines.append(
                f"  proposal ± {record.get('sigma_multiplier', '?')}σ, "
                f"bootstrap {record.get('n_bootstrap', '?')} replicates "
                f"(seed {record.get('bootstrap_seed', '?')})")
            window = record.get("window_settings") or {}
            if window:
                lines.append("  window: " + ", ".join(
                    f"{k}={v}" for k, v in sorted(window.items()) if v))
            manifest = record.get("test_manifest") or []
            if manifest:
                n_inc = sum(1 for r in manifest if r.get("included"))
                n_user = sum(1 for r in manifest
                             if r.get("excluded_by_user"))
                lines.append(
                    f"  manifest: {n_inc} included of {len(manifest)}"
                    + (f", {n_user} hand-excluded" if n_user else ""))
            if record.get("predecessor_uri"):
                lines.append(
                    "  predecessor: "
                    + record["predecessor_uri"].rsplit("#", 1)[-1])
            if record.get("timestamp"):
                lines.append(f"  written: {record['timestamp']}")
        return "\n".join(lines)

    def refresh(self) -> None:
        """Re-scan the folders (host calls this on activation and return)."""
        self._refresh_table()
