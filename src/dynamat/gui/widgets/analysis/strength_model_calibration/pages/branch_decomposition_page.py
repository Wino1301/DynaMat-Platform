"""Branch Decomposition Page — what each factor of the network does.

Role
----
Page 8 of the Strength-Model Calibration Wizard.  The network is::

    sigma = out_act( f_eps(eps) * f_rate(edot) * f_temp(T*) + delta )

and every aggregate metric on Pages 4-7 sums over that structure.  This
page takes it apart: a profile plot per factor on the right — the three
1D branches plus ``delta`` swept both ways — and on the left a ratio
table summarising each branch's ``max/min`` over the **data** range, a
contribution table for ``delta``, and a hidden-unit capacity table.
The tables read down the left column beside the plots rather than
stacked under them, where the numbers were footnote-sized.  Together
they are the cheapest complete descriptor of a run's surface
(``docs/SS316_PINN_CAMPAIGN.md`` §3), and the three things a good RMSE
can hide: a dead strain branch with temperature carrying the
hardening, a ±130 MPa coupling term reordering the rate curves at low
strain, and capacity that died in Phase 1 and was never recruited
back.

Three conventions this page exists to enforce:

- **Ratios are read over the data range, never the normalization box.**
  The trainer builds the box from the full trace, so its rate axis
  reaches down to 1 /s where no test lives; the same run 013
  checkpoint reads ×21838 over the box against ×1.134 over
  ``[220, 4736]``.  When no dataset is loaded the page falls back to
  the box and says so in the header, verbatim.  The capacity probe
  takes the same envelope, for the same reason: units counted dead
  over the box merely describe extrapolation.
- **The three ratios describe only the separable part.**  The delta
  table sits directly under them in the same pane, not behind a
  toggle — a run summary without it is incomplete.  The word "swing"
  did not survive contact with users; the table is labelled by what it
  measures (δ's contribution in MPa) and its last column spells out
  ``max − min``.
- **Capacity is reported, not judged.**  Dead units are ambiguous on
  their own — a half-dead rate branch is consistent with a ×1.13 job,
  while a half-dead strain branch is the degeneracy signature.  The
  table gives counts and the summary line names which sub-networks
  crossed a third; the reading stays with the user.

Compute is button-gated: it loads a ``.pt`` checkpoint and evaluates
several thousand network points, which is not something to fire on
page entry.

**A decomposition is per-network, and on ensembles the page says
which.**  The ensemble's median surface does not factor back into
branches (the median of per-member products is not a product of
medians), and dead-unit counts are properties of one network's
weights — so there is no "ensemble decomposition" to draw.  On an
ensemble run the page hosts the shared :class:`ModelBrowserWidget`:
the Ensemble row decomposes the **median member** and a label names
it (previously this happened silently), and every per-seed row
decomposes that member — the cross-member comparison this page is
actually good for (a collapsed ``f_eps`` on one member is exactly
what the ensemble median masks).

The one ensemble-shaped thing that *is* well defined: each branch is
a per-member 1D function, so the three profile tabs overlay **every
aggregated member's curve** on the Ensemble row (target member bold,
the rest thin, one colour each), swept over the same envelope so the
curves are comparable.  The tables and the δ tabs stay per-member —
those are the parts that do not aggregate.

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
  :func:`branch_profiles` / :func:`delta_swings` /
  :func:`evaluate_components` / :func:`saturation_profile` do every
  number on this page; the page is presentation only.
- :mod:`.ood_surfaces_page` — Page 9; the adjacent view of the same
  network as a composed surface rather than as factors.
- :mod:`.manifold_probes_page` — Page 15 ("Trajectory Probes"); the
  trajectory-side companion: where the hardening comes from, and
  NN-vs-analytic probes inside and outside the tested range.

Public API
----------
- :class:`BranchDecompositionPage`
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QFormLayout, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QScrollArea, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import TraceSpec
from ..widgets.model_browser_widget import ModelBrowserWidget
from ._diagnostics_source import (
    CHECKPOINT_CHOICES, evaluation_ranges, load_checkpoint, reference_test,
    resolve_artefact_dir, tstar_along,
)

logger = logging.getLogger(__name__)


#: Points per branch sweep.  Enough to resolve a non-monotone wiggle
#: without making the load+evaluate click feel slow.
_SWEEP_POINTS = 240

#: Strain levels of the coupling-contribution table, and one curve
#: each on the "δ vs ε̇" plot.  All low: that is where the campaign's
#: inversions live and where delta does its damage.
_DELTA_STRAINS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.04)

#: Rates (/s) of the coupling-contribution table columns, and one
#: curve each on the "δ vs ε" plot.
_DELTA_RATES: tuple[float, ...] = (500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0)

#: Colour cycle for the two δ plots' per-level curves.  Same hues as
#: the rate-decade bands in :mod:`._aggregate_overlay`, so a reader
#: moving between pages does not re-learn the mapping.  Both δ plots
#: draw at most six curves, so the cycle never wraps.
_DELTA_COLORS: tuple[str, ...] = (
    "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c564b",
)

#: The three separable branches, as ``(key, display)``.  Order is the
#: reading order of the ratio table and the plot tabs.
#:
#: No expectation bands here on purpose: the page reports what each
#: branch does and leaves the reading to the user.  A verdict column
#: used to compare the ratios against SS316-campaign targets (×2-3
#: rising for ``f_eps``, ×1.1-1.2 monotone for ``f_rate``, ≤×1.1 for
#: ``f_temp``); those bands are material-specific and nothing here
#: knows which material is loaded, so they were removed pending a
#: decision on where per-material expectations should live.
_BRANCHES: tuple[tuple[str, str], ...] = (
    ("eps",  "f_eps (strain)"),
    ("rate", "f_edot (strain rate)"),
    ("temp", "f_temp (T*)"),
)

#: Ratio table column headers.
_RATIO_HEADERS: tuple[str, ...] = ("Branch", "max/min", "Monotone")

#: Every sub-network of the architecture, as ``(key, display)``.  Same
#: reading order as :data:`_BRANCHES` with the coupling network
#: appended, because it is absent from pure-separable runs and its row
#: then reads "disabled" rather than disappearing.  Keys match the
#: :class:`SaturationProfile` payload.
_SUBNETS: tuple[tuple[str, str], ...] = (
    *_BRANCHES,
    ("coupling", "δ (coupling)"),
)

#: Capacity table column headers.  "Dead" is the constant-unit count —
#: units whose output range over the whole data sweep is below the
#: battery's ``constant_range``, i.e. capacity a bias could replace.
_CAPACITY_HEADERS: tuple[str, ...] = (
    "Sub-network", "Units", "Dead", "Saturated",
)

#: Dead fraction above which a sub-network is named in the capacity
#: summary line.  A third of the units constant over the data range is
#: where the campaign's degenerate branches separated from healthy
#: ones: run 021's collapsed ``f_eps`` read 16/32 at ``best_data``
#: against 2/32 at ``final`` (``docs/SS316_PINN_CAMPAIGN.md``,
#: saturation / dead-capacity probe).  A callout, not a verdict — the
#: rate branch sits half-dead in every healthy run too.
_DEAD_FRACTION_CALLOUT = 1.0 / 3.0

_STATUS_STYLE = "color: #cccccc; font-style: italic; padding: 4px;"
_WARN_STYLE = "color: #ffb300; font-weight: bold; padding: 4px;"


class BranchDecompositionPage(BaseWizardPage):
    """Per-factor profiles, ratios, δ's contribution, and dead capacity.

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
        One row per branch: ratio and monotonicity, unjudged.
    _delta_table : QTableWidget
        Strain rows × rate columns of ``delta``, plus a ``max − min``
        column.
    _delta_label : QLabel
        Line under the contribution table: the worst-row range, or the
        pure-separable notice.
    _capacity_table : QTableWidget
        One row per sub-network: unit count, dead (constant) units,
        saturated fraction.  Per-layer counts ride on each Dead cell's
        tooltip — the campaign's L1-vs-L2 readings are the interesting
        ones and there is no room for two more columns.
    _capacity_label : QLabel
        Summary line under the capacity table naming the sub-networks
        past :data:`_DEAD_FRACTION_CALLOUT`.
    _plots : dict[str, BasePlotWidget]
        Five tabs keyed ``eps`` / ``rate`` / ``temp`` (the branch
        profiles) plus ``delta_rate`` / ``delta_eps`` (δ swept along
        each axis).
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Branch Decomposition")
        self.setSubTitle(
            "Per-factor view of the network: sigma = out_act(f_eps · "
            "f_edot · f_temp + delta).  Pick a checkpoint and click "
            "Decompose."
        )

        self._browser_group: QWidget | None = None
        self._browser: ModelBrowserWidget | None = None
        self._checkpoint_combo: QComboBox | None = None
        self._compute_btn: QPushButton | None = None
        self._model_label: QLabel | None = None
        self._range_label: QLabel | None = None
        self._ratio_table: QTableWidget | None = None
        self._delta_table: QTableWidget | None = None
        self._delta_label: QLabel | None = None
        self._capacity_table: QTableWidget | None = None
        self._capacity_label: QLabel | None = None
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

    @staticmethod
    def _fill_width(table: QTableWidget, stretch_column: int = 0) -> None:
        """Make ``table`` span its viewport instead of hugging its text.

        ``resizeColumnsToContents`` leaves a three-column ratio table
        occupying a third of a 440 px pane with dead space to its
        right, which reads as a rendering fault rather than a design.
        Two shapes cover every table here: one label column absorbing
        the slack with the numeric columns sized to their content
        (``stretch_column >= 0``), or — for the delta table, whose
        eight columns are all numbers of the same width — every column
        stretched equally (``stretch_column < 0``).
        """
        header = table.horizontalHeader()
        if stretch_column < 0:
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            return
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(stretch_column, QHeaderView.ResizeMode.Stretch)

    def _setup_ui(self) -> None:
        """Build the left control + tables pane and the right plot pane."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: picker + envelope echo + all three tables ──
        # Scrolled: three group boxes plus the summary line overflow a
        # laptop-height wizard, and the capacity table is the one that
        # would be clipped away.
        left_pane = QScrollArea()
        left_pane.setWidgetResizable(True)
        left_pane.setFrameShape(QScrollArea.Shape.NoFrame)
        left_pane.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
        )
        left_content = QWidget()
        left_pane.setWidget(left_content)
        lp = QVBoxLayout(left_content)
        lp.setContentsMargins(0, 0, 0, 0)

        # Model browser — ensembles only (toggled on page entry).  A
        # decomposition is per-network; on the Ensemble row the median
        # member stands in and the label below the picker says so.
        self._browser_group = self._create_group_box("Available Models")
        bg = QVBoxLayout(self._browser_group)
        self._browser = ModelBrowserWidget(self.state)
        self._browser.model_selected.connect(self._on_model_selected)
        bg.addWidget(self._browser)
        self._browser_group.setVisible(False)
        lp.addWidget(self._browser_group)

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
        # Which network the decomposition describes — only shown on
        # ensembles, where the answer is not obvious.
        self._model_label = QLabel("")
        self._model_label.setWordWrap(True)
        self._model_label.setStyleSheet(_STATUS_STYLE)
        self._model_label.setVisible(False)
        pg.addRow(self._model_label)
        lp.addWidget(picker_group)

        btn_row = QHBoxLayout()
        self._compute_btn = QPushButton("Decompose")
        self._compute_btn.setToolTip(
            "Load the selected checkpoint, sweep each 1D branch and the "
            "coupling term over the data range, and count the hidden "
            "units that never move across that sweep."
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
        self._ratio_table = QTableWidget(len(_BRANCHES), len(_RATIO_HEADERS))
        self._ratio_table.setHorizontalHeaderLabels(list(_RATIO_HEADERS))
        self._ratio_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers,
        )
        self._ratio_table.setMaximumHeight(140)
        for row, (_key, display) in enumerate(_BRANCHES):
            self._ratio_table.setItem(row, 0, QTableWidgetItem(display))
            for col in range(1, len(_RATIO_HEADERS)):
                self._ratio_table.setItem(row, col, QTableWidgetItem("—"))
        self._fill_width(self._ratio_table)
        rg.addWidget(self._ratio_table)
        lp.addWidget(ratio_group)

        delta_group = self._create_group_box("Coupling Contribution (δ, MPa)")
        dg = QVBoxLayout(delta_group)
        self._delta_table = QTableWidget(
            len(_DELTA_STRAINS), len(_DELTA_RATES) + 2,
        )
        self._delta_table.setHorizontalHeaderLabels(
            ["Strain", *[f"{int(r)}/s" for r in _DELTA_RATES], "max − min"],
        )
        self._delta_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers,
        )
        self._delta_table.setMaximumHeight(170)
        self._delta_table.setToolTip(
            "How many MPa the coupling network adds to the separable "
            "product, across rates at fixed strain.  The last column is "
            "the largest minus the smallest contribution in that row: "
            "the three branch ratios describe only the separable part, "
            "and whenever coupling is enabled this is where rate "
            "inversions hide."
        )
        for row, strain in enumerate(_DELTA_STRAINS):
            self._delta_table.setItem(row, 0, QTableWidgetItem(f"{strain:.3f}"))
            for col in range(1, self._delta_table.columnCount()):
                self._delta_table.setItem(row, col, QTableWidgetItem("—"))
        self._fill_width(self._delta_table, stretch_column=-1)
        dg.addWidget(self._delta_table)

        # The "pure separable" notice used to be written into the
        # first data cell, which the equal-width stretch columns now
        # clip to "coupli…".  It gets its own line, matching the
        # capacity group below.
        self._delta_label = QLabel(
            "δ contributions appear here after Decompose."
        )
        self._delta_label.setWordWrap(True)
        self._delta_label.setStyleSheet(_STATUS_STYLE)
        dg.addWidget(self._delta_label)
        lp.addWidget(delta_group)

        capacity_group = self._create_group_box("Hidden-Unit Capacity")
        cg = QVBoxLayout(capacity_group)
        self._capacity_table = QTableWidget(
            len(_SUBNETS), len(_CAPACITY_HEADERS),
        )
        self._capacity_table.setHorizontalHeaderLabels(list(_CAPACITY_HEADERS))
        self._capacity_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers,
        )
        self._capacity_table.setMaximumHeight(160)
        self._capacity_table.setToolTip(
            "Dead = hidden units whose output never moves across the "
            "whole data sweep, so a bias in the next layer could "
            "replace them.  Saturated = share of activation samples in "
            "the flat regime.  Both are measured over the same "
            "envelope as the ratios above; hover a Dead cell for the "
            "per-layer split."
        )
        for row, (_key, display) in enumerate(_SUBNETS):
            self._capacity_table.setItem(row, 0, QTableWidgetItem(display))
            for col in range(1, len(_CAPACITY_HEADERS)):
                self._capacity_table.setItem(row, col, QTableWidgetItem("—"))
        self._fill_width(self._capacity_table)
        cg.addWidget(self._capacity_table)

        self._capacity_label = QLabel(
            "Dead-unit counts appear here after Decompose."
        )
        self._capacity_label.setWordWrap(True)
        self._capacity_label.setStyleSheet(_STATUS_STYLE)
        cg.addWidget(self._capacity_label)
        lp.addWidget(capacity_group)
        lp.addStretch()

        splitter.addWidget(left_pane)

        # ── Right pane: three branch profiles + δ swept both ways ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        tabs = QTabWidget()
        for key, tab_label in (
            ("eps",        "f_eps vs ε"),
            ("rate",       "f_edot vs ε̇"),
            ("temp",       "f_temp vs T*"),
            ("delta_rate", "δ vs ε̇"),
            ("delta_eps",  "δ vs ε"),
        ):
            self._plots[key] = self._create_plot(
                tab_widget=tabs, tab_name=tab_label,
            )
        rp.addWidget(tabs, stretch=1)

        splitter.addWidget(right_pane)

        # 40 / 60 — wider than the wizard's usual 35/65 because the
        # left pane now carries all three tables, the coupling one being
        # eight columns across.  Under the plots the delta table read
        # as a footnote; beside them it reads as the second half of
        # the decomposition, which is what it is.
        splitter.setStretchFactor(0, 40)
        splitter.setStretchFactor(1, 60)
        splitter.setSizes([440, 660])

        self._add_status_area()

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Toggle the model browser for ensembles and name the target.

        Nothing is computed on entry — Decompose stays button-gated —
        but on an ensemble the page must say up front *which* network
        a click would decompose, and offer the members.
        """
        if self._browser_group is not None:
            self._browser_group.setVisible(self.state.is_ensemble())
        if self.state.is_ensemble() and self._browser is not None:
            # populate() re-emits the default selection, which lands in
            # _on_model_selected and refreshes the target label.
            self._browser.populate()
        self._update_model_label()

    def _on_model_selected(self, model_id) -> None:
        """Clear the decomposition when the browser picks another model.

        The tables and plots describe one network; carrying them across
        a member switch would caption member A's dead-unit counts with
        member B's name.  Cheap to clear, explicit to recompute — same
        contract as the checkpoint combo.
        """
        del model_id  # state.selected_model_id is the read source
        self._clear_results()
        if self._range_label is not None:
            self._range_label.setText("Click Decompose to populate.")
            self._range_label.setStyleSheet(_STATUS_STYLE)
        self._update_model_label()

    def _update_model_label(self) -> None:
        """Name the network the next Decompose would load (ensembles only).

        Single-seed runs hide the line — there is only one network and
        the label would restate the run name.  On ensembles the
        Ensemble row names the median member and says why a member
        stands in: the ensemble's median surface does not factor into
        branches, so a per-network page has nothing else to show.
        """
        if self._model_label is None:
            return
        if not self.state.is_ensemble():
            self._model_label.setVisible(False)
            return
        target = resolve_artefact_dir(self.state)
        name = target.name if target is not None else "(unresolved)"
        if self.state.is_ensemble_row_selected():
            self._model_label.setText(
                f"Ensemble row → decomposing the median member ({name}). "
                f"A branch decomposition is per-network — the ensemble's "
                f"median surface does not factor into branches; pick a "
                f"per-seed row to inspect another member."
            )
        else:
            self._model_label.setText(f"Decomposing member: {name}.")
        self._model_label.setVisible(True)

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
        """Load the checkpoint, sweep every factor, fill all three tables."""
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
                branch_profiles, delta_swings, saturation_profile,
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
        capacity = saturation_profile(network, eps_grid, rate_grid, tstar_grid)
        delta_curves = self._delta_curves(network, eps_grid, rate_grid)

        member_overlays = None
        if self.state.is_ensemble() and self.state.is_ensemble_row_selected():
            member_overlays = self._member_overlays(
                filename, artefact_dir, eps_grid, rate_grid, tstar_grid,
            )

        self._render_profiles(profiles, member_overlays)
        self._render_delta_plots(delta_curves)
        self._populate_ratio_table(profiles)
        self._populate_delta_table(swings)
        self._populate_capacity_table(capacity)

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
            f"Decomposed {artefact_dir.name} · {filename} · coupling "
            f"{'enabled' if swings['coupling_enabled'] else 'disabled'}."
        )

    def _member_overlays(
        self,
        filename: str,
        target_dir,
        eps_grid: np.ndarray,
        rate_grid: np.ndarray,
        tstar_grid: np.ndarray,
    ) -> list[tuple[str, dict, bool]] | None:
        """Branch profiles for every aggregated member, on shared grids.

        Each branch is a per-member 1D function, so overlaying the
        member curves is meaningful even though the composed ensemble
        surface does not factor.  Every member is swept over the *same*
        grids as the target (the dataset envelope), so the curves are
        comparable point-for-point; a member whose own box differs is
        simply read over the shared envelope.

        Returns
        -------
        list of (label, profiles, is_target) or None
            One entry per aggregated member whose ``filename``
            checkpoint loaded, in member order.  ``label`` is the run
            folder's trailing token (``JCPINN_SS316_003`` → ``003``);
            ``is_target`` marks the entry whose folder is
            *target_dir* — the network the tables describe.  ``None``
            when fewer than two members load (an overlay of one curve
            is the single-member plot the page already draws).
        """
        from dynamat.models.calibration.pinn.assessment.run_battery import (
            branch_profiles,
        )

        result = self.state.training_result
        seed_results = getattr(result, "seed_results", None) or []
        idx = (
            getattr(result, "aggregated_seed_indices", None)
            or list(range(len(seed_results)))
        )
        target = Path(target_dir)
        overlays: list[tuple[str, dict, bool]] = []
        for i in idx:
            try:
                member_dir = Path(seed_results[i].output_dir)
            except (IndexError, AttributeError, TypeError):
                continue
            loaded = load_checkpoint(self.state, member_dir, filename)
            if loaded is None:
                logger.warning(
                    "Member %s has no '%s' checkpoint; left out of the "
                    "branch overlay.", member_dir.name, filename,
                )
                continue
            member_network, _layer = loaded
            overlays.append((
                member_dir.name.rsplit("_", 1)[-1],
                branch_profiles(
                    member_network, eps_grid, rate_grid, tstar_grid,
                ),
                member_dir == target,
            ))
        return overlays if len(overlays) >= 2 else None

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

    def _tstar_profile(self, strains: np.ndarray) -> np.ndarray:
        """T\\* along the reference trajectory at each of ``strains``.

        The array-shaped sibling of :meth:`_tstar_fn`, for the δ plots:
        those sweep hundreds of points per curve, and resolving the
        reference test once per point would rescan the cohort each
        time.  Falls back to zeros without a dataset, on the same
        reasoning — a pure ``(ε, ε̇)`` slice is still the right shape
        for reading a rate-dependent coupling.
        """
        grid = np.asarray(strains, dtype=np.float64)
        picked = reference_test(self.state)
        if picked is None:
            return np.zeros_like(grid)
        test, _rate = picked
        return np.asarray(tstar_along(test, grid), dtype=np.float64)

    def _delta_curves(self, network, eps_grid, rate_grid) -> dict | None:
        """δ swept along each axis, or ``None`` for a separable network.

        Two families, matching the two δ plot tabs and the two ways
        the coupling term misbehaves.  ``vs_rate`` holds one curve per
        :data:`_DELTA_STRAINS` level over the rate envelope — the
        continuous form of the contribution table, where a
        non-monotone curve *is* the rate inversion.  ``vs_strain``
        holds one curve per :data:`_DELTA_RATES` value over the strain
        envelope, which is the trajectory reading: how much of the
        stress at each strain came from coupling rather than from the
        separable product.

        Both are evaluated at the reference trajectory's T\\*, never a
        fixed one — δ is a function of all three inputs, so an
        invented T\\* reports a surface the network never saw.
        """
        if network.coupling is None:
            return None
        from dynamat.models.calibration.pinn.assessment.run_battery import (
            evaluate_components,
        )

        vs_rate = []
        for strain in _DELTA_STRAINS:
            tstar = float(self._tstar_profile(np.array([strain]))[0])
            values = evaluate_components(
                network,
                np.full(rate_grid.size, strain),
                rate_grid,
                np.full(rate_grid.size, tstar),
            )["delta"]
            vs_rate.append((strain, values))

        tstar_along_eps = self._tstar_profile(eps_grid)
        vs_strain = []
        for rate in _DELTA_RATES:
            values = evaluate_components(
                network,
                eps_grid,
                np.full(eps_grid.size, rate),
                tstar_along_eps,
            )["delta"]
            vs_strain.append((rate, values))

        return {
            "eps_grid": eps_grid,
            "rate_grid": rate_grid,
            "vs_rate": vs_rate,
            "vs_strain": vs_strain,
        }

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def _render_profiles(self, profiles, member_overlays=None) -> None:
        """Draw the branch tabs — one line, or every member overlaid.

        Without *member_overlays* (single-seed runs, per-seed rows, or
        an overlay that failed to assemble) each tab draws the target
        network's curve alone, as before.  With overlays — the
        Ensemble row — every aggregated member's curve is drawn, one
        colour each, the target member bold and suffixed ``(median)``;
        the title still reports the target's ratio, because the ratio
        table below describes that network.  A curve that separates
        from the bundle is the point of the view: a collapsed branch
        on one member that the ensemble median masks.
        """
        for key, display in _BRANCHES:
            plot = self._plots.get(key)
            if plot is None:
                continue
            profile = profiles[key]
            plot.clear()
            if member_overlays:
                specs = []
                for m_idx, (label, m_profiles, is_target) in enumerate(
                    member_overlays,
                ):
                    m_profile = m_profiles[key]
                    color = _DELTA_COLORS[m_idx % len(_DELTA_COLORS)]
                    specs.append(TraceSpec(
                        x=m_profile["grid"], y=m_profile["values"],
                        label=f"{label} (median)" if is_target else label,
                        style={
                            "color": color, "linestyle": "-",
                            "linewidth": 2.2 if is_target else 1.0,
                            "alpha": 1.0 if is_target else 0.75,
                        },
                    ))
                plot.plot_traces(specs)
                plot.set_title(
                    f"{display} — {len(member_overlays)} members · "
                    f"median max/min {profile['ratio']:.3f}"
                )
                plot.enable_legend()
            else:
                plot.plot_traces([TraceSpec(
                    x=profile["grid"], y=profile["values"], label=display,
                    style={
                        "color": "#1f77b4", "linestyle": "-",
                        "linewidth": 1.6,
                    },
                )])
                plot.set_title(f"{display} — max/min {profile['ratio']:.3f}")
            plot.set_xlabel(
                {"eps": "Strain", "rate": "Strain rate (/s)", "temp": "T*"}[key],
            )
            plot.set_ylabel("Branch factor")
            plot.enable_grid()
            if key == "rate":
                # Rates span a decade or more; the branch is fit against
                # a log-normalized input, so log-x is the axis the
                # network actually sees.
                self._set_log_x(plot)
            plot.refresh()

    def _render_delta_plots(self, curves) -> None:
        """Draw the two δ tabs, or say the network is pure separable."""
        for key, message in (
            ("delta_rate", "Coupling disabled — δ ≡ 0 (pure separable)"),
            ("delta_eps",  "Coupling disabled — δ ≡ 0 (pure separable)"),
        ):
            plot = self._plots.get(key)
            if plot is None:
                continue
            plot.clear()
            if curves is None:
                plot.set_title(message)
                plot.refresh()

        if curves is None:
            return

        rate_plot = self._plots.get("delta_rate")
        if rate_plot is not None:
            rate_plot.plot_traces([
                TraceSpec(
                    x=curves["rate_grid"], y=values, label=f"ε = {strain:.3f}",
                    style={
                        "color": _DELTA_COLORS[index % len(_DELTA_COLORS)],
                        "linestyle": "-", "linewidth": 1.6,
                    },
                )
                for index, (strain, values) in enumerate(curves["vs_rate"])
            ])
            rate_plot.set_title("δ across rates, at fixed strain")
            rate_plot.set_xlabel("Strain rate (/s)")
            rate_plot.set_ylabel("δ contribution (MPa)")
            rate_plot.enable_grid()
            rate_plot.enable_legend()
            self._set_log_x(rate_plot)
            rate_plot.refresh()

        eps_plot = self._plots.get("delta_eps")
        if eps_plot is not None:
            eps_plot.plot_traces([
                TraceSpec(
                    x=curves["eps_grid"], y=values, label=f"{int(rate)} /s",
                    style={
                        "color": _DELTA_COLORS[index % len(_DELTA_COLORS)],
                        "linestyle": "-", "linewidth": 1.6,
                    },
                )
                for index, (rate, values) in enumerate(curves["vs_strain"])
            ])
            eps_plot.set_title("δ along strain, at fixed rate")
            eps_plot.set_xlabel("Strain")
            eps_plot.set_ylabel("δ contribution (MPa)")
            eps_plot.enable_grid()
            eps_plot.enable_legend()
            eps_plot.refresh()

    @staticmethod
    def _set_log_x(plot) -> None:
        """Put ``plot`` on a log rate axis, tolerating a non-mpl backend."""
        if not hasattr(plot, "get_axes"):
            return
        try:
            plot.get_axes().set_xscale("log")
        except Exception as e:
            logger.debug("Could not set log-x on the rate plot: %s", e)

    def _populate_ratio_table(self, profiles) -> None:
        """Fill the three-row ratio table."""
        if self._ratio_table is None:
            return
        for row, (key, _display) in enumerate(_BRANCHES):
            profile = profiles[key]
            ratio = float(profile["ratio"])
            monotone = bool(profile["monotone"])
            self._ratio_table.setItem(row, 1, QTableWidgetItem(f"{ratio:.3f}"))
            self._ratio_table.setItem(
                row, 2, QTableWidgetItem("yes" if monotone else "no"),
            )

    def _populate_delta_table(self, swings) -> None:
        """Fill the coupling table, or say the network is pure separable."""
        if self._delta_table is None:
            return
        if not swings["coupling_enabled"]:
            for row in range(self._delta_table.rowCount()):
                for col in range(1, self._delta_table.columnCount()):
                    self._delta_table.setItem(row, col, QTableWidgetItem("—"))
            self._set_delta_note(
                "Coupling disabled — this run is purely separable, so the "
                "three ratios above describe the whole surface.",
                warn=False,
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
        self._set_delta_note(
            f"Largest contribution range across rates: "
            f"{swings['max_swing_mpa']:.1f} MPa.  A row whose value grows "
            "then falls is a rate inversion the aggregate metrics cannot "
            "see.",
            warn=False,
        )

    def _set_delta_note(self, text: str, *, warn: bool) -> None:
        """Write the line under the contribution table."""
        if self._delta_label is None:
            return
        self._delta_label.setText(text)
        self._delta_label.setStyleSheet(_WARN_STYLE if warn else _STATUS_STYLE)

    def _populate_capacity_table(self, capacity) -> None:
        """Fill the dead-capacity table and write its summary line.

        Reports counts only.  Dead units mean opposite things per
        sub-network — the rate branch runs half-dead in every healthy
        SS316 run because its job is ×~1.1, while the same count on the
        strain branch is the degeneracy the ratio table is showing
        above — so the summary names which sub-networks crossed
        :data:`_DEAD_FRACTION_CALLOUT` and stops there.
        """
        if self._capacity_table is None:
            return

        flagged: list[str] = []
        present = 0
        for row, (key, display) in enumerate(_SUBNETS):
            stats = capacity.get(key)
            if stats is None:
                # Pure-separable run: the coupling row stays in place
                # and says so, rather than vanishing and leaving the
                # reader to wonder whether the probe skipped it.
                self._capacity_table.setItem(row, 1, QTableWidgetItem("—"))
                self._capacity_table.setItem(
                    row, 2, QTableWidgetItem("disabled"),
                )
                self._capacity_table.setItem(row, 3, QTableWidgetItem("—"))
                continue

            present += 1
            units = int(stats["units"])
            dead = int(stats["constant_units"])
            dead_item = QTableWidgetItem(f"{dead} / {units}")
            layers = stats["layers"]
            if layers:
                dead_item.setToolTip(" · ".join(
                    f"L{layer['layer']}: {layer['constant_units']}"
                    f"/{layer['units']}"
                    for layer in layers
                ))
            self._capacity_table.setItem(row, 1, QTableWidgetItem(str(units)))
            self._capacity_table.setItem(row, 2, dead_item)
            self._capacity_table.setItem(
                row, 3,
                QTableWidgetItem(f"{stats['frac_saturated'] * 100:.1f}%"),
            )
            if units and dead / units > _DEAD_FRACTION_CALLOUT:
                flagged.append(f"{display} ({dead}/{units})")

        if self._capacity_label is None:
            return
        if flagged:
            self._capacity_label.setText(
                f"{len(flagged)} of {present} sub-networks carry more than "
                f"a third dead capacity: {', '.join(flagged)}.  Read "
                "against the ratios above — a near-flat branch has "
                "little to represent."
            )
            self._capacity_label.setStyleSheet(_WARN_STYLE)
        else:
            self._capacity_label.setText(
                f"No sub-network exceeds a third dead capacity "
                f"({present} probed).  Width is not binding at this "
                "checkpoint."
            )
            self._capacity_label.setStyleSheet(_STATUS_STYLE)

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def nextId(self) -> int:
        """Chain to the Trajectory Probes page.

        The two diagnostic pages are a pair — factors first, then
        trajectories — and Trajectory Probes carries an appended page id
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
        """Blank the plots + all three tables back to their empty state."""
        for plot in self._plots.values():
            if plot:
                plot.clear()
                plot.refresh()
        for table in (
            self._ratio_table, self._delta_table, self._capacity_table,
        ):
            if table is None:
                continue
            for row in range(table.rowCount()):
                for col in range(1, table.columnCount()):
                    table.setItem(row, col, QTableWidgetItem("—"))
        if self._delta_label is not None:
            self._delta_label.setText(
                "δ contributions appear here after Decompose."
            )
            self._delta_label.setStyleSheet(_STATUS_STYLE)
        if self._capacity_label is not None:
            self._capacity_label.setText(
                "Dead-unit counts appear here after Decompose."
            )
            self._capacity_label.setStyleSheet(_STATUS_STYLE)

    def _clear_display(self) -> None:
        """Reset everything after a wizard restart."""
        self._clear_results()
        if self._browser is not None:
            self._browser.clear()
        if self._model_label is not None:
            self._model_label.setVisible(False)
        if self._range_label is not None:
            self._range_label.setText("Click Decompose to populate.")
            self._range_label.setStyleSheet(_STATUS_STYLE)
