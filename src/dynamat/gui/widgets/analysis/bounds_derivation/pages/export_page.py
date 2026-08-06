"""Bounds export page — validate-then-write of the derivation folder.

Page 4 (final) of the bounds-derivation wizard.  Shows the assembled
card — corridors, references, dataset envelope, provenance — with the
destination the slot allocator will use, and a Write button that calls
:func:`~dynamat.models.calibration.bounds.writer.write_bounds_derivation`
(which itself validates the corridor set before touching disk).  When a
folder-card predecessor exists, an opt-out checkbox amends it in place
with ``dyn:supersededBy`` pointing at the new card — legacy graph cards
need no amendment: the folder index outranks the graph walk for new
runs the moment the first versioned card exists.

Finish is gated on a successful write — leaving without writing is what
Cancel is for.

Ontology Terms
--------------
- ``dyn:supersededBy`` — stamped on the predecessor folder card.
- Everything the writer emits — see
  :mod:`dynamat.models.calibration.bounds.writer`.

Related Modules
---------------
- :mod:`dynamat.models.calibration.bounds.writer` — the emission layer.
- :mod:`dynamat.ontology.query.export_control` — resolves the open vs
  restricted calibration root for the material.
- :mod:`..derivation_wizard` — hosts this page.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtWidgets import (
    QCheckBox, QLabel, QPushButton, QTextEdit, QVBoxLayout,
)

from ....base.base_wizard_page import BaseWizardPage, guarded_slot

logger = logging.getLogger(__name__)


class BoundsExportPage(BaseWizardPage):
    """Summary + write gate for the derivation folder."""

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)
        self.setTitle("Export Bounds Card")
        self.setSubTitle(
            "Review the card and write the derivation folder."
        )
        self._summary: QTextEdit | None = None
        self._dest_label: QLabel | None = None
        self._supersede_box: QCheckBox | None = None
        self._write_btn: QPushButton | None = None

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        summary_group = self._create_group_box("Derivation Summary")
        sg = QVBoxLayout(summary_group)
        self._summary = QTextEdit()
        self._summary.setReadOnly(True)
        sg.addWidget(self._summary)
        layout.addWidget(summary_group, stretch=1)

        self._dest_label = QLabel("")
        self._dest_label.setWordWrap(True)
        layout.addWidget(self._dest_label)

        self._supersede_box = QCheckBox(
            "Mark the predecessor card superseded by the new card"
        )
        self._supersede_box.setToolTip(
            "Amends the predecessor folder card in place with "
            "dyn:supersededBy so it stops being offered to new runs.  "
            "Only folder cards can be amended; a legacy hand-authored "
            "card is outranked automatically once this card exists."
        )
        layout.addWidget(self._supersede_box)

        self._write_btn = QPushButton("Write Derivation Folder")
        self._write_btn.clicked.connect(self._on_write)
        layout.addWidget(self._write_btn)

        self._add_status_area()

    # ------------------------------------------------------------------

    def _resolve_destination(self) -> tuple[Path, str]:
        """Resolve ``(calibration_root, material_slug)`` for the write.

        Export-control aware: a restricted material's derivation lands
        in the restricted twin, same routing as calibration runs.
        """
        from dynamat.config import Config
        from dynamat.ontology.query.calibration_browse_queries import (
            _material_slug,
        )
        from dynamat.ontology.query.export_control import (
            calibration_root_for_material,
        )

        try:
            root = calibration_root_for_material(
                self.ontology_manager, self.state.material_uri,
            )
        except Exception as e:
            logger.warning("Export-control routing failed (%s) — using "
                           "the open calibration root", e)
            root = Path(Config.CALIBRATION_DIR)
        return Path(root), _material_slug(self.state.material_name)

    def initializePage(self) -> None:
        super().initializePage()
        self._refresh_summary()

    def _refresh_summary(self) -> None:
        """Rebuild the summary text + destination preview from state."""
        s = self.state
        model = s.fit_model
        result = s.fit_result
        if model is None or result is None:
            self._summary.setPlainText("No fit result on state.")
            return

        from dynamat.models.calibration.bounds.writer import (
            allocate_bounds_slot,
        )

        root, slug = self._resolve_destination()
        folder_name, _ = allocate_bounds_slot(
            root / slug / "bounds", model.family, slug,
        )

        ds = s.dataset
        n_manual = len(s.excluded_test_uris or [])
        boot = s.bootstrap_sigma or {}
        carried = s.carried_over or {}
        lines = [
            f"Material:            {s.material_name}  ({s.material_uri})",
            f"Model family:        {model.family}  (resolved: {model.key})",
            f"Destination:         {root / slug / 'bounds' / folder_name}",
            "",
            f"Tests:               {result.n_tests} included"
            + (f", {n_manual} hand-excluded" if n_manual else ""),
            f"Fit RMS:             {result.rms_residual:.2f} MPa over "
            f"{result.n_effective} points",
            f"Bootstrap:           {s.n_bootstrap} replicates, "
            f"seed {s.bootstrap_seed}",
            f"Proposal rule:       center ± {s.sigma_multiplier:g}·σ",
            "",
            f"Reference rate:      {s.bounds_edot_ref:g} /s"
            if s.bounds_edot_ref is not None else "Reference rate:      —",
            f"Surface T* ref:      {s.bounds_tstar_ref:g}"
            if s.bounds_tstar_ref is not None else "Surface T* ref:      —",
            "",
            "Corridors:",
        ]
        for name in model.param_names:
            lo, hi = (s.corridors or {}).get(name, (None, None))
            theta = result.params.get(name)
            sig = boot.get(name)
            src = carried.get(name)
            row = f"  {name:>4}:  "
            if lo is None:
                row += "MISSING"
            else:
                row += f"[{lo:.6g}, {hi:.6g}]"
            if theta is not None:
                row += f"   (θ = {theta:.6g}"
                row += f", σ = {sig:.4g})" if sig else ")"
            if src:
                row += f"   carried over from {src}"
            lines.append(row)

        if ds is not None:
            dom = ds.suggested_input_domain()
            lines += [
                "",
                "Derivation envelope (recorded on the card):",
                f"  strain:       [{dom['eps'][0]:.4g}, {dom['eps'][1]:.4g}]",
                f"  strain rate:  [{dom['rate'][0]:.4g}, "
                f"{dom['rate'][1]:.4g}] /s",
                f"  T*:           [{dom['tstar'][0]:.4g}, "
                f"{dom['tstar'][1]:.4g}]",
            ]

        lines.append("")
        if s.predecessor_uri:
            pred = s.predecessor_uri.rsplit("#", 1)[-1]
            if s.predecessor_folder:
                lines.append(f"Predecessor:         {pred} (folder card — "
                             "supersedable in place)")
            else:
                lines.append(f"Predecessor:         {pred} (legacy graph "
                             "card — outranked automatically)")
        else:
            lines.append("Predecessor:         none (first versioned card "
                         "for this material/family)")

        self._summary.setPlainText("\n".join(lines))
        self._dest_label.setText(
            f"Will write: {root / slug / 'bounds' / folder_name}"
        )

        has_folder_pred = s.predecessor_folder is not None
        self._supersede_box.setEnabled(
            has_folder_pred and s.written_folder is None)
        # Revising an already superseded / deprecated card: the
        # predecessor is off the roster regardless, and repointing its
        # supersededBy would rewrite the existing chain — offer the
        # amendment but default it off.
        pred_live = getattr(s.revise_source, "is_live", True)
        self._supersede_box.setChecked(has_folder_pred and pred_live)

        if s.written_folder is not None:
            self._write_btn.setEnabled(False)
            self.set_status(f"Written: {s.written_folder}")

    # ------------------------------------------------------------------

    @guarded_slot("Bounds Export Failed")
    def _on_write(self) -> None:
        s = self.state
        model = s.fit_model
        result = s.fit_result
        if model is None or result is None or not s.corridors:
            self.show_warning(
                "Nothing to Write",
                "Run the fit and author the corridors before exporting.",
            )
            return

        from dynamat.models.calibration.bounds.writer import (
            mark_superseded, write_bounds_derivation,
        )
        from dynamat.ontology.query.bounds_card_index import list_bounds_cards

        root, slug = self._resolve_destination()
        ds = s.dataset
        dom = ds.suggested_input_domain() if ds is not None else {}
        derivation_ranges = {
            "strain": dom.get("eps"),
            "strain_rate": dom.get("rate"),
            "tstar": dom.get("tstar"),
        }
        window_settings = {
            "stress_drop_fraction": s.get_config_value("hasStressDropFraction"),
            "min_stress_threshold": s.get_config_value("hasMinStressThreshold"),
            "min_strain_threshold": s.get_config_value("hasMinStrainThreshold"),
            "batch_uris": list(s.batch_uris or []),
        }

        folder = write_bounds_derivation(
            root,
            slug,
            s.material_uri,
            model,
            result,
            s.corridors,
            bootstrap_sigma=s.bootstrap_sigma,
            n_bootstrap=s.n_bootstrap,
            bootstrap_seed=s.bootstrap_seed,
            sigma_multiplier=s.sigma_multiplier,
            carried_over=s.carried_over,
            edot_ref=s.bounds_edot_ref,
            surface_tstar_ref=s.bounds_tstar_ref,
            derivation_ranges=derivation_ranges,
            window_settings=window_settings,
            test_manifest=ds.manifest_records() if ds is not None else None,
            created_by_uri=self.get_current_user(),
            predecessor_uri=s.predecessor_uri,
        )
        s.written_folder = folder

        # Supersede the folder-card predecessor with the new card's URI,
        # read back from the folder just written (single source for the
        # URI construction: the writer).
        if (self._supersede_box.isChecked()
                and s.predecessor_folder is not None):
            new_cards = [
                c for c in list_bounds_cards(
                    [root], slug, s.material_uri, model.family,
                )
                if Path(c.folder) == Path(folder)
            ]
            if new_cards:
                mark_superseded(s.predecessor_folder, new_cards[0].card_uri)
                self.logger.info(
                    "Predecessor %s superseded by %s",
                    s.predecessor_uri, new_cards[0].card_uri,
                )
            else:
                self.logger.warning(
                    "Could not re-discover the new card in %s — "
                    "predecessor left unamended", folder,
                )

        self._write_btn.setEnabled(False)
        self._supersede_box.setEnabled(False)
        self.set_status(f"Written: {folder}")
        self._refresh_summary()

    def validatePage(self) -> bool:
        """Finish requires a written folder — abandoning is Cancel's job."""
        if self.state.written_folder is None:
            self.show_warning(
                "Not Written",
                "Write the derivation folder before finishing, or Cancel "
                "to discard the derivation.",
            )
            return False
        return True
