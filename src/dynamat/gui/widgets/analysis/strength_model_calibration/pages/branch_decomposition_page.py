"""Branch Decomposition Page — what each factor of the network does.

Role
----
Page 8 of the Strength-Model Calibration Wizard.  The network is::

    sigma = out_act( f_eps(eps) * f_rate(edot) * f_temp(T*) + delta )

and every aggregate metric on Pages 4-7 sums over that structure.  This
page takes it apart: one profile plot per 1D branch, a ratio table
summarising each branch's ``max/min`` over the **data** range, and a
coupling-swing table for ``delta``.  Together they are the cheapest
complete descriptor of a run's surface
(``docs/SS316_PINN_CAMPAIGN.md`` §3), and the pair of things that a
good RMSE can hide: a dead strain branch with temperature carrying the
hardening, and a ±130 MPa coupling term reordering the rate curves at
low strain.

Two conventions this page exists to enforce:

- **Ratios are read over the data range, never the normalization box.**
  The trainer builds the box from the full trace, so its rate axis
  reaches down to 1 /s where no test lives; the same run 013
  checkpoint reads ×21838 over the box against ×1.134 over
  ``[220, 4736]``.  When no dataset is loaded the page falls back to
  the box and says so in the header, verbatim.
- **The three ratios describe only the separable part.**  The delta
  table is shown beside them, not behind a toggle — a run summary
  without it is incomplete.

Compute is button-gated: it loads a ``.pt`` checkpoint and evaluates
several hundred network points, which is not something to fire on page
entry.

Ontology Terms
--------------
None read or written.  Inputs are ``.pt`` checkpoints plus the
in-memory :class:`CalibrationDataset`; nothing here participates in the
export.

Related Modules
---------------
- :mod:`._diagnostics_source` — checkpoint resolution + the data-range
  envelope, shared with :mod:`.manifold_probes_page`.
- :mod:`dynamat.models.calibration.pinn.assessment.run_battery` —
  :func:`branch_profiles` / :func:`delta_swings` do every number on
  this page; the page is presentation only.
- :mod:`.ood_surfaces_page` — Page 9; the adjacent view of the same
  network as a composed surface rather than as factors.
- :mod:`.manifold_probes_page` — Page 15; the trajectory-side
  companion (hardening attribution, NN-vs-analytic probes).

Public API
----------
- :class:`BranchDecompositionPage`
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QFormLayout, QHBoxLayout, QLabel,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import TraceSpec
from ._diagnostics_source import (
    CHECKPOINT_CHOICES, evaluation_ranges, load_checkpoint, reference_test,
    resolve_artefact_dir, tstar_along,
)

logger = logging.getLogger(__name__)


#: Points per branch sweep.  Enough to resolve a non-monotone wiggle
#: without making the load+evaluate click feel slow.
_SWEEP_POINTS = 240

#: Strain levels of the coupling-swing table.  All low: that is where
#: the campaign's inversions live and where delta does its damage.
_DELTA_STRAINS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.04)

#: Rates (/s) of the coupling-swing table columns.
_DELTA_RATES: tuple[float, ...] = (500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0)

#: Per-branch expectations, as ``(key, display, low, high, want_monotone,
#: target text)``.  Targets are campaign-derived: ``f_eps`` should carry
#: the hardening (×2-3 rising); ``f_rate`` should land near the measured
#: rate sensitivity (×1.1-1.2, monotone); ``f_temp`` should be nearly
#: flat because T\* is structurally unidentifiable from this dataset
#: (§4.5) — a large ``f_temp`` means the branch absorbed something
#: else's variance.
_BRANCH_SPECS: tuple[tuple[str, str, float, float, bool, str], ...] = (
    ("eps",  "f_eps (strain)",       2.0, 3.0, True,  "healthy 2-3x, rising"),
    ("rate", "f_edot (strain rate)", 1.1, 1.2, True,  "target ~1.1-1.2x, monotone"),
    ("temp", "f_temp (T*)",          0.0, 1.1, False, "target <= 1.1x"),
)

#: Ratio table column headers.
_RATIO_HEADERS: tuple[str, ...] = ("Branch", "max/min", "Monotone", "Verdict")

_STATUS_STYLE = "color: #cccccc; font-style: italic; padding: 4px;"
_WARN_STYLE = "color: #ffb300; font-weight: bold; padding: 4px;"


class BranchDecompositionPage(BaseWizardPage):
    """Per-branch profiles, ratios, and the coupling swing.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.output_dir`` (or the active
        seed's) for the checkpoint files and ``state.dataset`` for the
        sweep envelope + the reference trajectory the coupling table
        evaluates along.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.

    Attributes
    ----------
    _checkpoint_combo : QComboBox
        Which snapshot to decompose (:data:`CHECKPOINT_CHOICES`).
        Changing it clears the tables and plots — the decomposition is
        per-checkpoint and must be recomputed explicitly.
    _compute_btn : QPushButton
        Loads the checkpoint and runs the sweep.
    _range_label : QLabel
        Header echo of the swept envelope and whether it came from the
        dataset or the normalization box.
    _ratio_table : QTableWidget
        One row per branch: ratio, monotonicity, verdict.
    _delta_table : QTableWidget
        Strain rows × rate columns of ``delta``, plus a swing column.
    _plots : dict[str, BasePlotWidget]
        Three tabs keyed ``eps`` / ``rate`` / ``temp``.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Branch Decomposition")
        self.setSubTitle(
            "Per-factor view of the network: sigma = out_act(f_eps · "
            "f_edot · f_temp + delta).  Pick a checkpoint and click "
            "Decompose."
        )

        self._checkpoint_combo: QComboBox | None = None
        self._compute_btn: QPushButton | None = None
        self._range_label: QLabel | None = None
        self._ratio_table: QTableWidget | None = None
        self._delta_table: QTableWidget | None = None
        self._plots: dict[str, Any] = {}

    def _view_mode_protected_buttons(self) -> list[QPushButton]:
        """Keep Decompose available in view mode.

        See Also
        --------
        BaseWizardPage._view_mode_protected_buttons

        Nothing here writes state or artefacts — the decomposition is a
        read of a checkpoint already on disk, which is exactly what a
        user browsing a past run wants.
        """
        return []

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left control + ratio pane and the right plot pane."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: checkpoint picker + envelope echo + ratios ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        picker_group = self._create_group_box("Checkpoint")
        pg = QFormLayout(picker_group)
        self._checkpoint_combo = QComboBox()
        for label, filename in CHECKPOINT_CHOICES:
            self._checkpoint_combo.addItem(label, filename)
        self._checkpoint_combo.setToolTip(
            "Training snapshot to decompose.  A run is many networks — "
            "'Best data' can latch mid-curriculum in a qualitatively "
            "different state from 'Final' (see the Model Evolution "
            "page's epoch labels)."
        )
        self._checkpoint_combo.currentIndexChanged.connect(
            self._on_checkpoint_changed,
        )
        pg.addRow("Snapshot:", self._checkpoint_combo)
        lp.addWidget(picker_group)

        btn_row = QHBoxLayout()
        self._compute_btn = QPushButton("Decompose")
        self._compute_btn.setToolTip(
            "Load the selected checkpoint, sweep each 1D branch over "
            "the data range, and evaluate the coupling term across "
            "rates at four low strains."
        )
        self._compute_btn.clicked.connect(self._on_compute)
        btn_row.addWidget(self._compute_btn)
        btn_row.addStretch()
        lp.addLayout(btn_row)

        self._range_label = QLabel("Click Decompose to populate.")
        self._range_label.setWordWrap(True)
        self._range_label.setStyleSheet(_STATUS_STYLE)
        lp.addWidget(self._range_label)

        ratio_group = self._create_group_box("Branch Ratios (data range)")
        rg = QVBoxLayout(ratio_group)
        self._ratio_table = QTableWidget(len(_BRANCH_SPECS), len(_RATIO_HEADERS))
        self._ratio_table.setHorizontalHeaderLabels(list(_RATIO_HEADERS))
        self._ratio_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers,
        )
        self._ratio_table.horizontalHeader().setStretchLastSection(True)
        self._ratio_table.setMaximumHeight(140)
        for row, (_, display, *_rest) in enumerate(_BRANCH_SPECS):
            self._ratio_table.setItem(row, 0, QTableWidgetItem(display))
            for col in range(1, len(_RATIO_HEADERS)):
                self._ratio_table.setItem(row, col, QTableWidgetItem("—"))
        rg.addWidget(self._ratio_table)
        lp.addWidget(ratio_group)
        lp.addStretch()

        splitter.addWidget(left_pane)

        # ── Right pane: three branch plots + the coupling table ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        tabs = QTabWidget()
        for key, tab_label in (
            ("eps",  "f_eps vs ε"),
            ("rate", "f_edot vs ε̇"),
            ("temp", "f_temp vs T*"),
        ):
            self._plots[key] = self._create_plot(
                tab_widget=tabs, tab_name=tab_label,
            )
        rp.addWidget(tabs, stretch=1)

        delta_group = self._create_group_box("Coupling Swing (δ, MPa)")
        dg = QVBoxLayout(delta_group)
        self._delta_table = QTableWidget(
            len(_DELTA_STRAINS), len(_DELTA_RATES) + 2,
        )
        self._delta_table.setHorizontalHeaderLabels(
            ["Strain", *[f"{int(r)}/s" for r in _DELTA_RATES], "Swing (MPa)"],
        )
        self._delta_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers,
        )
        self._delta_table.setMaximumHeight(170)
        self._delta_table.setToolTip(
            "δ across rates at fixed strain.  The three branch ratios "
            "describe only the separable part; whenever coupling is "
            "enabled this is where rate inversions hide."
        )
        for row, strain in enumerate(_DELTA_STRAINS):
            self._delta_table.setItem(row, 0, QTableWidgetItem(f"{strain:.3f}"))
            for col in range(1, self._delta_table.columnCount()):
                self._delta_table.setItem(row, col, QTableWidgetItem("—"))
        dg.addWidget(self._delta_table)
        rp.addWidget(delta_group)

        splitter.addWidget(right_pane)

        splitter.setStretchFactor(0, 33)
        splitter.setStretchFactor(1, 67)
        splitter.setSizes([370, 730])

        self._add_status_area()

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------

    def _on_checkpoint_changed(self, index: int) -> None:
        """Clear the view when the snapshot choice changes."""
        del index  # the combo itself is the read source
        self._clear_results()
        self._range_label.setText(
            f"'{self._checkpoint_combo.currentText()}' selected — click "
            "Decompose."
        )
        self._range_label.setStyleSheet(_STATUS_STYLE)

    def _on_compute(self) -> None:
        """Load the checkpoint, sweep the branches, fill both tables."""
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
        network, _layer = loaded

        try:
            from dynamat.models.calibration.pinn.assessment.run_battery import (
                branch_profiles, delta_swings,
            )
        except ImportError as e:
            self.show_warning(
                "Dependencies Missing",
                f"Could not import the assessment battery: {e}",
            )
            return

        ranges = evaluation_ranges(self.state, network)
        eps_grid = np.linspace(ranges.eps[0], ranges.eps[1], _SWEEP_POINTS)
        rate_grid = np.geomspace(
            max(ranges.rate[0], 1.0), max(ranges.rate[1], 2.0), _SWEEP_POINTS,
        )
        tstar_grid = np.linspace(ranges.tstar[0], ranges.tstar[1], _SWEEP_POINTS)

        profiles = branch_profiles(network, eps_grid, rate_grid, tstar_grid)
        swings = delta_swings(
            network, _DELTA_STRAINS, _DELTA_RATES, self._tstar_fn(),
        )

        self._render_profiles(profiles)
        self._populate_ratio_table(profiles)
        self._populate_delta_table(swings)

        self._range_label.setText(
            f"Swept over the {ranges.source} envelope — "
            f"ε [{ranges.eps[0]:.4g}, {ranges.eps[1]:.4g}], "
            f"ε̇ [{ranges.rate[0]:.4g}, {ranges.rate[1]:.4g}] /s, "
            f"T* [{ranges.tstar[0]:.4g}, {ranges.tstar[1]:.4g}]."
        )
        self._range_label.setStyleSheet(
            _STATUS_STYLE if ranges.from_dataset else _WARN_STYLE
        )
        self.set_status(
            f"Decomposed {filename} · coupling "
            f"{'enabled' if swings['coupling_enabled'] else 'disabled'}."
        )

    def _tstar_fn(self):
        """``(strain, rate) -> T*`` along the dataset's reference test.

        δ is a function of all three inputs, so evaluating it at an
        invented T\\* would report a surface the network never saw.
        Falls back to ``0.0`` when no dataset is loaded — the table
        then reads as a pure ``(ε, ε̇)`` slice, which is still the
        right shape for spotting a rate-dependent coupling.
        """
        picked = reference_test(self.state)
        if picked is None:
            return lambda strain, rate: 0.0
        test, _rate = picked

        def _tstar(strain: float, rate: float) -> float:
            del rate  # one trajectory; T* is read off strain
            return float(tstar_along(test, [strain])[0])

        return _tstar

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def _render_profiles(self, profiles) -> None:
        """Draw one line per branch into its tab."""
        for key, display, *_rest in _BRANCH_SPECS:
            plot = self._plots.get(key)
            if plot is None:
                continue
            profile = profiles[key]
            plot.clear()
            plot.plot_traces([TraceSpec(
                x=profile["grid"], y=profile["values"], label=display,
                style={"color": "#1f77b4", "linestyle": "-", "linewidth": 1.6},
            )])
            plot.set_title(f"{display} — max/min {profile['ratio']:.3f}")
            plot.set_xlabel(
                {"eps": "Strain", "rate": "Strain rate (/s)", "temp": "T*"}[key],
            )
            plot.set_ylabel("Branch factor")
            plot.enable_grid()
            if key == "rate" and hasattr(plot, "get_axes"):
                # Rates span a decade or more; the branch is fit against
                # a log-normalized input, so log-x is the axis the
                # network actually sees.
                try:
                    plot.get_axes().set_xscale("log")
                except Exception as e:
                    logger.debug("Could not set log-x on the rate plot: %s", e)
            plot.refresh()

    @staticmethod
    def _verdict(ratio: float, monotone: bool, spec) -> str:
        """Compare one branch against its campaign-derived expectation."""
        _key, _display, low, high, want_monotone, target = spec
        if not np.isfinite(ratio):
            return f"unreadable ({target})"
        if ratio < low:
            state = "below target"
        elif ratio > high:
            state = "above target"
        else:
            state = "in range"
        if want_monotone and not monotone:
            state += ", NON-MONOTONE"
        return f"{state} — {target}"

    def _populate_ratio_table(self, profiles) -> None:
        """Fill the three-row ratio table."""
        if self._ratio_table is None:
            return
        for row, spec in enumerate(_BRANCH_SPECS):
            profile = profiles[spec[0]]
            ratio = float(profile["ratio"])
            monotone = bool(profile["monotone"])
            self._ratio_table.setItem(row, 1, QTableWidgetItem(f"{ratio:.3f}"))
            self._ratio_table.setItem(
                row, 2, QTableWidgetItem("yes" if monotone else "no"),
            )
            self._ratio_table.setItem(
                row, 3, QTableWidgetItem(self._verdict(ratio, monotone, spec)),
            )
        self._ratio_table.resizeColumnsToContents()

    def _populate_delta_table(self, swings) -> None:
        """Fill the coupling table, or say the network is pure separable."""
        if self._delta_table is None:
            return
        if not swings["coupling_enabled"]:
            for row in range(self._delta_table.rowCount()):
                for col in range(1, self._delta_table.columnCount()):
                    self._delta_table.setItem(row, col, QTableWidgetItem("—"))
            self._delta_table.setItem(
                0, 1, QTableWidgetItem("coupling disabled (pure separable)"),
            )
            return
        for row, entry in enumerate(swings["rows"]):
            if row >= self._delta_table.rowCount():
                break
            for col, value in enumerate(entry["deltas"], start=1):
                if col >= self._delta_table.columnCount() - 1:
                    break
                self._delta_table.setItem(
                    row, col, QTableWidgetItem(f"{value:.1f}"),
                )
            self._delta_table.setItem(
                row, self._delta_table.columnCount() - 1,
                QTableWidgetItem(f"{entry['swing_mpa']:.1f}"),
            )
        self._delta_table.resizeColumnsToContents()

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def nextId(self) -> int:
        """Chain to the Manifold Probes page.

        The two diagnostic pages are a pair — factors first, then
        trajectories — and Manifold Probes carries an appended page id
        (the wizard's stable-ids convention forbids renumbering), so
        the link has to be explicit rather than falling through to the
        next larger id.
        """
        from ..constants import PAGE_MANIFOLD_PROBES
        return PAGE_MANIFOLD_PROBES

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_results(self) -> None:
        """Blank the plots + both tables back to their empty state."""
        for plot in self._plots.values():
            if plot:
                plot.clear()
                plot.refresh()
        if self._ratio_table is not None:
            for row in range(self._ratio_table.rowCount()):
                for col in range(1, self._ratio_table.columnCount()):
                    self._ratio_table.setItem(row, col, QTableWidgetItem("—"))
        if self._delta_table is not None:
            for row in range(self._delta_table.rowCount()):
                for col in range(1, self._delta_table.columnCount()):
                    self._delta_table.setItem(row, col, QTableWidgetItem("—"))

    def _clear_display(self) -> None:
        """Reset everything after a wizard restart."""
        self._clear_results()
        if self._range_label is not None:
            self._range_label.setText("Click Decompose to populate.")
            self._range_label.setStyleSheet(_STATUS_STYLE)
