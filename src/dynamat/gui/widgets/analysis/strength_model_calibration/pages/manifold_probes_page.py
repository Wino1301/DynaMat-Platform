"""Manifold Probes Page — on- and off-trajectory behaviour.

Role
----
Page 15 of the Strength-Model Calibration Wizard (reached from Page 8,
Branch Decomposition, which chains here explicitly).  Where Page 8 takes
the network apart by factor, this page walks it along and off the data
manifold and asks three questions the aggregate metrics cannot:

1. **Which branch is carrying the hardening?**  Along the
   median-rate trajectory, the cumulative ``ln`` gains of ``f_eps`` and
   ``f_temp`` are compared point by point.  T\\* is over 99% explained
   by strain alone on an SHPB dataset (``docs/SS316_PINN_CAMPAIGN.md``
   §4.5), which lets the temperature branch absorb strain hardening
   without any penalty from the data loss.  Run 014's ``best_data``
   snapshot was exactly that degenerate state — a dead ``f_eps`` with
   ``f_temp`` doing the work — while its ``final`` was healthy.
2. **Does the network agree with its own analytic head at low
   strain?**  The equilibrium-gated window opens a data hole below
   ε ≈ 0.05; a free NN overshoots there by hundreds of MPa (§4.4).
   The on-manifold table reads NN against the analytic model across
   exactly that region.
3. **What happens off the ribbon?**  Because T\\* tracks strain, every
   training point lies on a thin ribbon in the ``(ε, T*)`` plane.  The
   corner probes step deliberately off it — high strain at low
   temperature, low strain at high temperature — where nothing
   constrains the network.

Compute is button-gated; every number comes from
:mod:`dynamat.models.calibration.pinn.assessment.run_battery`.

Ontology Terms
--------------
None read or written.

Related Modules
---------------
- :mod:`._diagnostics_source` — checkpoint resolution, the data-range
  envelope, and the median-rate reference trajectory; shared with
  :mod:`.branch_decomposition_page`.
- :mod:`dynamat.models.calibration.pinn.assessment.run_battery` —
  :func:`hardening_attribution` / :func:`model_comparison` /
  :func:`corner_probes`.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`load_constitutive_model` returns the analytic parameter layer
  the two comparison tables evaluate against.

Public API
----------
- :class:`ManifoldProbesPage`
"""

from __future__ import annotations

import logging

import numpy as np

from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QFormLayout, QHBoxLayout, QLabel,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from ....base.base_wizard_page import BaseWizardPage
from ._diagnostics_source import (
    CHECKPOINT_CHOICES, FALLBACK_RATE, evaluation_ranges, load_checkpoint,
    reference_test, resolve_artefact_dir, tstar_along,
)

logger = logging.getLogger(__name__)


#: Strains sampled by the hardening-attribution table.  Dense below
#: 0.05 because that is where the T\*-leakage verdict is decided, then
#: spread out to show whether the strain branch ever takes over.
_HARDENING_STRAINS: tuple[float, ...] = (
    0.004, 0.01, 0.03, 0.06, 0.1, 0.15, 0.25, 0.35,
)

#: Low-strain strains for the on-manifold NN-vs-analytic table — the
#: equilibrium-gated data hole.
_ON_MANIFOLD_STRAINS: tuple[float, ...] = (
    0.004, 0.008, 0.012, 0.016, 0.02, 0.025, 0.03,
)

#: NN-vs-analytic disagreement (MPa) above which the off-manifold probe
#: is called out.  Below this the two surfaces are close enough that a
#: MAT_015 / MAT_224 pair tell the same story; above it they do not.
_OFF_MANIFOLD_WARN_MPA = 150.0

_HARDENING_HEADERS: tuple[str, ...] = (
    "ε", "σ_NN (MPa)", "cum ln-gain f_eps", "cum ln-gain f_temp",
)
_COMPARISON_HEADERS: tuple[str, ...] = (
    "ε", "T*", "σ_NN (MPa)", "σ_model (MPa)", "|diff| (MPa)",
)
_CORNER_LABELS: tuple[str, ...] = (
    "ε_max, T*_low", "ε_min, T*_high", "mid, mid",
)

_STATUS_STYLE = "color: #cccccc; font-style: italic; padding: 4px;"
_WARN_STYLE = "color: #ffb300; font-weight: bold; padding: 4px;"


class ManifoldProbesPage(BaseWizardPage):
    """Hardening attribution + on/off-manifold NN-vs-analytic probes.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads the active model's artefact
        directory for checkpoints and ``state.dataset`` for the
        reference trajectory and the ``(ε, T*)`` envelope.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.

    Attributes
    ----------
    _checkpoint_combo : QComboBox
        Snapshot to probe (:data:`CHECKPOINT_CHOICES`).
    _compute_btn : QPushButton
        Runs all three probes against the selected snapshot.
    _context_label : QLabel
        Echo of the trajectory (test id + rate) and envelope source.
    _hardening_table, _on_manifold_table, _corner_table : QTableWidget
        The three result tables.
    _hardening_verdict, _corner_verdict : QLabel
        One-line verdicts under the tables they describe, styled as a
        warning when the probe fails.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Manifold Probes")
        self.setSubTitle(
            "Which branch carries the hardening, how the network "
            "compares to its analytic head at low strain, and what "
            "happens off the (ε, T*) ribbon."
        )

        self._checkpoint_combo: QComboBox | None = None
        self._compute_btn: QPushButton | None = None
        self._context_label: QLabel | None = None
        self._hardening_table: QTableWidget | None = None
        self._on_manifold_table: QTableWidget | None = None
        self._corner_table: QTableWidget | None = None
        self._hardening_verdict: QLabel | None = None
        self._corner_verdict: QLabel | None = None

    def _view_mode_protected_buttons(self) -> list[QPushButton]:
        """Keep Run Probes available in view mode.

        See Also
        --------
        BaseWizardPage._view_mode_protected_buttons

        The probes are a read of an on-disk checkpoint; they write
        nothing, so browsing a past run is exactly the case they serve.
        """
        return []

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_table(self, headers, rows: int, max_height: int) -> QTableWidget:
        """Build a read-only table with ``headers`` and blank cells."""
        table = QTableWidget(rows, len(headers))
        table.setHorizontalHeaderLabels(list(headers))
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setStretchLastSection(True)
        table.setMaximumHeight(max_height)
        for row in range(rows):
            for col in range(len(headers)):
                table.setItem(row, col, QTableWidgetItem("—"))
        return table

    def _setup_ui(self) -> None:
        """Stack the control strip and the three probe blocks."""
        layout = self._create_base_layout()

        picker_group = self._create_group_box("Checkpoint")
        pg = QFormLayout(picker_group)
        self._checkpoint_combo = QComboBox()
        for label, filename in CHECKPOINT_CHOICES:
            self._checkpoint_combo.addItem(label, filename)
        self._checkpoint_combo.setToolTip(
            "Training snapshot to probe.  Hardening attribution is the "
            "check that separates a healthy 'final' from a degenerate "
            "'best data' — run both."
        )
        self._checkpoint_combo.currentIndexChanged.connect(
            self._on_checkpoint_changed,
        )
        pg.addRow("Snapshot:", self._checkpoint_combo)
        layout.addWidget(picker_group)

        btn_row = QHBoxLayout()
        self._compute_btn = QPushButton("Run Probes")
        self._compute_btn.setToolTip(
            "Evaluate the selected checkpoint along the dataset's "
            "median-rate trajectory and at three off-manifold corners."
        )
        self._compute_btn.clicked.connect(self._on_compute)
        btn_row.addWidget(self._compute_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self._context_label = QLabel("Click Run Probes to populate.")
        self._context_label.setWordWrap(True)
        self._context_label.setStyleSheet(_STATUS_STYLE)
        layout.addWidget(self._context_label)

        hardening_group = self._create_group_box(
            "Hardening Attribution (median-rate trajectory)",
        )
        hg = QVBoxLayout(hardening_group)
        self._hardening_table = self._build_table(
            _HARDENING_HEADERS, len(_HARDENING_STRAINS), 230,
        )
        self._hardening_table.setToolTip(
            "Cumulative ln-gain of each branch from the first strain "
            "point.  f_temp out-gaining f_eps below ε 0.05 means the "
            "temperature branch is carrying strain hardening."
        )
        hg.addWidget(self._hardening_table)
        self._hardening_verdict = QLabel("")
        self._hardening_verdict.setWordWrap(True)
        self._hardening_verdict.setStyleSheet(_STATUS_STYLE)
        hg.addWidget(self._hardening_verdict)
        layout.addWidget(hardening_group)

        on_group = self._create_group_box("On-Manifold NN vs Model (low strain)")
        og = QVBoxLayout(on_group)
        self._on_manifold_table = self._build_table(
            _COMPARISON_HEADERS, len(_ON_MANIFOLD_STRAINS), 210,
        )
        self._on_manifold_table.setToolTip(
            "Trajectory-consistent T* at each strain, mid rate.  The "
            "equilibrium-gated window opens a data hole here, so a "
            "free NN can overshoot the head by hundreds of MPa."
        )
        og.addWidget(self._on_manifold_table)
        layout.addWidget(on_group)

        corner_group = self._create_group_box("Off-Manifold Corner Probes")
        cg = QVBoxLayout(corner_group)
        self._corner_table = self._build_table(
            ("Corner", *_COMPARISON_HEADERS), len(_CORNER_LABELS), 130,
        )
        for row, label in enumerate(_CORNER_LABELS):
            self._corner_table.setItem(row, 0, QTableWidgetItem(label))
        cg.addWidget(self._corner_table)
        self._corner_verdict = QLabel("")
        self._corner_verdict.setWordWrap(True)
        self._corner_verdict.setStyleSheet(_STATUS_STYLE)
        cg.addWidget(self._corner_verdict)
        layout.addWidget(corner_group)

        layout.addStretch()
        self._add_status_area()

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------

    def _on_checkpoint_changed(self, index: int) -> None:
        """Clear the tables when the snapshot choice changes."""
        del index  # the combo itself is the read source
        self._clear_results()
        self._context_label.setText(
            f"'{self._checkpoint_combo.currentText()}' selected — click "
            "Run Probes."
        )
        self._context_label.setStyleSheet(_STATUS_STYLE)

    def _on_compute(self) -> None:
        """Load the checkpoint and run all three probes."""
        if not self.state.has_training_result():
            self.show_warning("No Results", "No training results in state yet.")
            return
        artefact_dir = resolve_artefact_dir(self.state)
        if artefact_dir is None:
            self.show_warning(
                "No Artefacts",
                "Could not resolve an artefact directory for the "
                "selected model.",
            )
            return

        filename = str(self._checkpoint_combo.currentData())
        loaded = load_checkpoint(self.state, artefact_dir, filename)
        if loaded is None:
            self.show_warning(
                "Checkpoint Unavailable",
                f"{filename} could not be loaded from {artefact_dir}.",
            )
            return
        network, layer = loaded

        try:
            from dynamat.models.calibration.pinn.assessment.run_battery import (
                corner_probes, hardening_attribution, model_comparison,
            )
        except ImportError as e:
            self.show_warning(
                "Dependencies Missing",
                f"Could not import the assessment battery: {e}",
            )
            return

        ranges = evaluation_ranges(self.state, network)
        picked = reference_test(self.state)
        if picked is None:
            rate = FALLBACK_RATE
            trajectory_label = f"no dataset — {rate:.0f} /s, T* = 0"
            hardening_tstar = np.zeros(len(_HARDENING_STRAINS))
            on_manifold_tstar = np.zeros(len(_ON_MANIFOLD_STRAINS))
        else:
            test, rate = picked
            trajectory_label = f"{test.test_id} at {rate:.0f} /s"
            hardening_tstar = tstar_along(test, _HARDENING_STRAINS)
            on_manifold_tstar = tstar_along(test, _ON_MANIFOLD_STRAINS)

        hardening = hardening_attribution(
            network, _HARDENING_STRAINS, hardening_tstar, rate,
        )
        on_manifold = model_comparison(
            network, layer, _ON_MANIFOLD_STRAINS, rate, on_manifold_tstar,
        )
        corners = corner_probes(
            network, layer, ranges.eps, ranges.tstar, rate,
        )

        self._populate_hardening(hardening)
        self._populate_comparison(self._on_manifold_table, on_manifold, offset=0)
        self._populate_comparison(self._corner_table, corners, offset=1)
        self._populate_corner_verdict(corners)

        self._context_label.setText(
            f"Trajectory: {trajectory_label}.  Corner probes swept over "
            f"the {ranges.source} envelope — ε [{ranges.eps[0]:.4g}, "
            f"{ranges.eps[1]:.4g}], T* [{ranges.tstar[0]:.4g}, "
            f"{ranges.tstar[1]:.4g}]."
        )
        self._context_label.setStyleSheet(
            _STATUS_STYLE if ranges.from_dataset else _WARN_STYLE
        )
        self.set_status(f"Probed {filename} on {trajectory_label}.")

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def _populate_hardening(self, hardening) -> None:
        """Fill the attribution table + its T*-leakage verdict."""
        table = self._hardening_table
        if table is None:
            return
        rows = hardening["rows"]
        table.setRowCount(len(rows))
        for row_idx, entry in enumerate(rows):
            for col, text in enumerate((
                f"{entry['strain']:.4g}",
                f"{entry['sigma_mpa']:.1f}",
                f"{entry['ln_gain_eps']:+.4f}",
                f"{entry['ln_gain_temp']:+.4f}",
            )):
                table.setItem(row_idx, col, QTableWidgetItem(text))
        table.resizeColumnsToContents()

        if hardening["leakage"]:
            self._hardening_verdict.setText(
                "T*-leakage: temperature branch carrying strain "
                f"hardening (f_temp out-gains f_eps at ε "
                f"{hardening['leakage_strain']:.4g}).  This snapshot's "
                "hardening is not attributable to strain."
            )
            self._hardening_verdict.setStyleSheet(_WARN_STYLE)
        else:
            self._hardening_verdict.setText(
                "Strain branch leads the cumulative gain below ε 0.05 — "
                "no T*-leakage on this trajectory."
            )
            self._hardening_verdict.setStyleSheet(_STATUS_STYLE)

    @staticmethod
    def _populate_comparison(table, rows, *, offset: int) -> None:
        """Fill a NN-vs-model table; ``offset`` skips a leading label column."""
        if table is None:
            return
        for row_idx, entry in enumerate(rows):
            if row_idx >= table.rowCount():
                break
            for col, text in enumerate((
                f"{entry['strain']:.4g}",
                f"{entry['tstar']:.5g}",
                f"{entry['sigma_nn']:.1f}",
                f"{entry['sigma_model']:.1f}",
                f"{entry['abs_diff_mpa']:.1f}",
            ), start=offset):
                table.setItem(row_idx, col, QTableWidgetItem(text))
        table.resizeColumnsToContents()

    def _populate_corner_verdict(self, corners) -> None:
        """Warn when any corner disagreement clears the MPa threshold."""
        if self._corner_verdict is None:
            return
        worst = max((row["abs_diff_mpa"] for row in corners), default=0.0)
        if worst > _OFF_MANIFOLD_WARN_MPA:
            self._corner_verdict.setText(
                f"Off-manifold disagreement reaches {worst:.0f} MPa "
                f"(> {_OFF_MANIFOLD_WARN_MPA:.0f} MPa): the tabulated "
                "and analytic cards describe different materials away "
                "from the data ribbon."
            )
            self._corner_verdict.setStyleSheet(_WARN_STYLE)
        else:
            self._corner_verdict.setText(
                f"Worst off-manifold disagreement {worst:.0f} MPa — "
                f"within the {_OFF_MANIFOLD_WARN_MPA:.0f} MPa "
                "expectation."
            )
            self._corner_verdict.setStyleSheet(_STATUS_STYLE)

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def nextId(self) -> int:
        """Return to the OOD Surfaces page.

        This page carries an appended id (15) so the wizard's stable-ids
        convention is preserved, which means the default "next larger
        id" rule would skip the rest of the evaluation workflow.  The
        chain is Page 8 → here → Page 9 onward.
        """
        from ..constants import PAGE_OOD_SURFACES
        return PAGE_OOD_SURFACES

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_results(self) -> None:
        """Blank the three tables and both verdict lines."""
        for table, rows in (
            (self._hardening_table, len(_HARDENING_STRAINS)),
            (self._on_manifold_table, len(_ON_MANIFOLD_STRAINS)),
            (self._corner_table, len(_CORNER_LABELS)),
        ):
            if table is None:
                continue
            table.setRowCount(rows)
            start = 1 if table is self._corner_table else 0
            for row in range(rows):
                for col in range(start, table.columnCount()):
                    table.setItem(row, col, QTableWidgetItem("—"))
        if self._corner_table is not None:
            for row, label in enumerate(_CORNER_LABELS):
                self._corner_table.setItem(row, 0, QTableWidgetItem(label))
        for verdict in (self._hardening_verdict, self._corner_verdict):
            if verdict is not None:
                verdict.setText("")
                verdict.setStyleSheet(_STATUS_STYLE)

    def _clear_display(self) -> None:
        """Reset everything after a wizard restart."""
        self._clear_results()
        if self._context_label is not None:
            self._context_label.setText("Click Run Probes to populate.")
            self._context_label.setStyleSheet(_STATUS_STYLE)
