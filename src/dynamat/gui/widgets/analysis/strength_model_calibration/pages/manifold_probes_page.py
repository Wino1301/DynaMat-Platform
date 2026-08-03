"""Trajectory Probes Page — inside the tested range, and outside it.

Role
----
Page 15 of the Strength-Model Calibration Wizard (reached from Page 8,
Branch Decomposition, which chains here explicitly).  Where Page 8
takes the network apart by factor, this page walks it along a measured
test and then past the end of what any test covered, asking three
questions the aggregate metrics cannot — one per column of a single
row, read left to right:

1. **Where does the hardening come from?**  Along the median-rate
   test, the cumulative ``ln`` gains of ``f_eps`` and ``f_temp`` are
   compared point by point.  T\\* is over 99% explained by strain
   alone on an SHPB dataset (``docs/SS316_PINN_CAMPAIGN.md`` §4.5),
   which lets the temperature branch absorb strain hardening without
   any penalty from the data loss.  Run 014's ``best_data`` snapshot
   was exactly that degenerate state — a dead ``f_eps`` with
   ``f_temp`` doing the work — while its ``final`` was healthy.
2. **Does the network agree with its own analytic model at low
   strain?**  The equilibrium-gated window opens a data hole below
   ε ≈ 0.05; a free NN overshoots there by hundreds of MPa (§4.4).
   The inside-the-range table reads NN against the analytic model
   across exactly that region.
3. **What does it predict where no test went?**  Because T\\* tracks
   strain, every training point sits on a thin ribbon through the
   ``(ε, T*)`` plane — high strain only ever comes with high
   temperature, because the strain is what heated the specimen.  The
   corner probes step deliberately off that ribbon (high strain held
   cold, low strain held hot), where nothing in the data constrains
   the network and the two cards can disagree freely.

That ribbon is the "manifold" the page id still carries
(``PAGE_MANIFOLD_PROBES``, kept under the wizard's stable-ids rule);
nothing user-facing uses the word — a table column has to say what it
holds without a glossary.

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
    QAbstractItemView, QComboBox, QHBoxLayout, QLabel,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from ....base.base_wizard_page import BaseWizardPage
from ._diagnostics_source import (
    CHECKPOINT_CHOICES, FALLBACK_RATE, evaluation_ranges, load_checkpoint,
    reference_test, resolve_artefact_dir, tstar_along,
)

logger = logging.getLogger(__name__)


#: Strains sampled by the hardening-source table.  Dense below 0.05
#: because that is where the temperature branch takes over when it
#: does, then spread out to show whether the strain branch ever wins
#: it back.
_HARDENING_STRAINS: tuple[float, ...] = (
    0.004, 0.01, 0.03, 0.06, 0.1, 0.15, 0.25, 0.35,
)

#: Strains for the inside-the-range NN-vs-model table — the
#: equilibrium-gated data hole at low strain.
_IN_RANGE_STRAINS: tuple[float, ...] = (
    0.004, 0.008, 0.012, 0.016, 0.02, 0.025, 0.03,
)

#: Headers name the quantity, not the symbol it has in the loss
#: formulation: ``cum ln-gain f_eps`` said nothing to anyone who had
#: not read the trainer.  The values are unchanged — cumulative ``ln``
#: gain of each branch since the first strain point, so the larger
#: number is the branch carrying the stress rise.
_HARDENING_HEADERS: tuple[str, ...] = (
    "Strain ε", "σ NN (MPa)",
    "Strain branch gain (ln)", "Temperature branch gain (ln)",
)
_COMPARISON_HEADERS: tuple[str, ...] = (
    "Strain ε", "T* (homologous)",
    "σ NN (MPa)", "σ model (MPa)", "Gap (MPa)",
)
_CORNER_LABELS: tuple[str, ...] = (
    "High strain, cold", "Low strain, hot", "Mid strain, mid T*",
)

_STATUS_STYLE = "color: #cccccc; font-style: italic; padding: 4px;"
_WARN_STYLE = "color: #ffb300; font-weight: bold; padding: 4px;"


class ManifoldProbesPage(BaseWizardPage):
    """Hardening source + NN-vs-model probes, inside the range and out.

    Class name and page id keep ``Manifold`` under the wizard's
    stable-ids rule; the title the user reads is "Trajectory Probes".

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
    _hardening_table, _in_range_table, _corner_table : QTableWidget
        The three result tables, one per column of the probe row.
        Numbers only — the pass/fail lines that used to sit under the
        first and third are gone (see :meth:`_populate_hardening`).
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Trajectory Probes")
        self.setSubTitle(
            "Where the hardening comes from along a measured test, how "
            "the network compares with its analytic model at low "
            "strain, and what it predicts at strain / temperature "
            "combinations no test reached."
        )

        self._checkpoint_combo: QComboBox | None = None
        self._compute_btn: QPushButton | None = None
        self._context_label: QLabel | None = None
        self._hardening_table: QTableWidget | None = None
        self._in_range_table: QTableWidget | None = None
        self._corner_table: QTableWidget | None = None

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

    def _build_table(self, headers, rows: int) -> QTableWidget:
        """Build a read-only table with ``headers`` and blank cells."""
        table = QTableWidget(rows, len(headers))
        table.setHorizontalHeaderLabels(list(headers))
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setStretchLastSection(True)
        for row in range(rows):
            for col in range(len(headers)):
                table.setItem(row, col, QTableWidgetItem("—"))
        return table

    def _setup_ui(self) -> None:
        """Slim control bar above three side-by-side probe columns.

        The three probes are read together — a dead strain branch on
        the left is what makes the low-strain gap in the middle and the
        corner disagreement on the right mean anything — so they share
        one row rather than stacking down a scroll.  Each column is a
        group box holding its table; the pass/fail lines that used to
        sit under two of them are gone, pending a decision on where
        per-material expectations belong.

        Group titles say inside / outside the tested range rather than
        on- / off-manifold: the distinction the user needs is whether
        a number is backed by data, which is what those words mean
        here.
        """
        layout = self._create_base_layout()

        # Control bar: snapshot picker and the compute button on one
        # line, so the three columns below start near the top of the
        # page instead of a third of the way down it.
        control_group = self._create_group_box("Checkpoint")
        cbar = QHBoxLayout(control_group)
        cbar.addWidget(QLabel("Snapshot:"))
        self._checkpoint_combo = QComboBox()
        for label, filename in CHECKPOINT_CHOICES:
            self._checkpoint_combo.addItem(label, filename)
        self._checkpoint_combo.setToolTip(
            "Training snapshot to probe.  Where the hardening comes "
            "from is the check that separates a healthy 'final' from a "
            "degenerate 'best data' — run both."
        )
        self._checkpoint_combo.currentIndexChanged.connect(
            self._on_checkpoint_changed,
        )
        cbar.addWidget(self._checkpoint_combo)
        self._compute_btn = QPushButton("Run Probes")
        self._compute_btn.setToolTip(
            "Evaluate the selected checkpoint along the dataset's "
            "median-rate test and at three strain / temperature "
            "corners no test reached."
        )
        self._compute_btn.clicked.connect(self._on_compute)
        cbar.addWidget(self._compute_btn)
        cbar.addStretch()
        layout.addWidget(control_group)

        self._context_label = QLabel("Click Run Probes to populate.")
        self._context_label.setWordWrap(True)
        self._context_label.setStyleSheet(_STATUS_STYLE)
        layout.addWidget(self._context_label)

        # ── Three probe columns, one row ──  Stretch weights track
        # column counts (4 / 5 / 6) so no table is squeezed into a
        # horizontal scroll while a narrower neighbour has slack.
        columns = QHBoxLayout()
        layout.addLayout(columns, stretch=1)

        hardening_group = self._create_group_box(
            "Where the hardening comes from (along a measured test)",
        )
        hg = QVBoxLayout(hardening_group)
        self._hardening_table = self._build_table(
            _HARDENING_HEADERS, len(_HARDENING_STRAINS),
        )
        self._hardening_table.setToolTip(
            "How much each branch has multiplied the stress since the "
            "first strain point, as a cumulative ln gain.  The larger "
            "number is the branch doing the hardening — if that is the "
            "temperature branch below ε 0.05, the fit is attributing "
            "strain hardening to heating."
        )
        hg.addWidget(self._hardening_table, stretch=1)
        columns.addWidget(hardening_group, stretch=len(_HARDENING_HEADERS))

        in_range_group = self._create_group_box(
            "NN vs model — inside the tested range (low strain)",
        )
        og = QVBoxLayout(in_range_group)
        self._in_range_table = self._build_table(
            _COMPARISON_HEADERS, len(_IN_RANGE_STRAINS),
        )
        self._in_range_table.setToolTip(
            "Both cards evaluated at the temperature the measured test "
            "actually had at each strain, mid rate.  The "
            "equilibrium-gated window opens a data hole here, so a "
            "free NN can overshoot the analytic model by hundreds of "
            "MPa."
        )
        og.addWidget(self._in_range_table, stretch=1)
        columns.addWidget(in_range_group, stretch=len(_COMPARISON_HEADERS))

        corner_group = self._create_group_box(
            "NN vs model — outside the tested range (corners)",
        )
        cg = QVBoxLayout(corner_group)
        self._corner_table = self._build_table(
            ("Condition", *_COMPARISON_HEADERS), len(_CORNER_LABELS),
        )
        self._corner_table.setToolTip(
            "Strain and temperature combinations no test produced — "
            "high strain held cold, low strain held hot.  Nothing in "
            "the data constrains either card here, so a large gap "
            "means the tabulated and analytic exports describe "
            "different materials away from the measured conditions."
        )
        for row, label in enumerate(_CORNER_LABELS):
            self._corner_table.setItem(row, 0, QTableWidgetItem(label))
        cg.addWidget(self._corner_table, stretch=1)
        columns.addWidget(corner_group, stretch=len(_COMPARISON_HEADERS) + 1)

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
            in_range_tstar = np.zeros(len(_IN_RANGE_STRAINS))
        else:
            test, rate = picked
            trajectory_label = f"{test.test_id} at {rate:.0f} /s"
            hardening_tstar = tstar_along(test, _HARDENING_STRAINS)
            in_range_tstar = tstar_along(test, _IN_RANGE_STRAINS)

        hardening = hardening_attribution(
            network, _HARDENING_STRAINS, hardening_tstar, rate,
        )
        in_range = model_comparison(
            network, layer, _IN_RANGE_STRAINS, rate, in_range_tstar,
        )
        corners = corner_probes(
            network, layer, ranges.eps, ranges.tstar, rate,
        )

        self._populate_hardening(hardening)
        self._populate_comparison(self._in_range_table, in_range, offset=0)
        self._populate_comparison(self._corner_table, corners, offset=1)

        self._context_label.setText(
            f"Measured test: {trajectory_label}.  Corners taken from "
            f"the {ranges.source} range — ε [{ranges.eps[0]:.4g}, "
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
        """Fill the hardening-source table.

        ``hardening['leakage']`` — the battery's T\\*-leakage flag,
        raised when ``f_temp``'s cumulative ln-gain passes ``f_eps``'s
        below strain 0.05 — is deliberately not rendered.  The two
        ln-gain columns show the same thing without fixing a cutoff;
        the flag stays available in the battery for whatever the
        expectation layer turns out to be.
        """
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
        """Blank the three tables."""
        for table, rows in (
            (self._hardening_table, len(_HARDENING_STRAINS)),
            (self._in_range_table, len(_IN_RANGE_STRAINS)),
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

    def _clear_display(self) -> None:
        """Reset everything after a wizard restart."""
        self._clear_results()
        if self._context_label is not None:
            self._context_label.setText("Click Run Probes to populate.")
            self._context_label.setStyleSheet(_STATUS_STYLE)
