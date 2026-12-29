"""Dataset Exploration Page — Load calibration data, preview, summarise.

Page 2 of the Strength-Model Calibration Wizard.  Consumes the filter +
gate state populated by :class:`DQVSetupPage`, calls the data-loader
worker, and renders the loaded :class:`CalibrationDataset` as a
horizontal split: Load Data + manifest table on the left, three
preview tabs on the right (Stress-Strain, Adiabatic Heating Coverage,
Loading Windows).  Going Back to Page 1 preserves all gate / filter
selections; clicking Load Data re-runs the loader with whatever Page 1
currently holds.

The curves are colored by strain rate, or by any other value the "Color
by" selector above the tabs offers: those that differ between the loaded
tests, from the curves and from their test and specimen records
(:mod:`dynamat.ontology.query.comparison_fields`).  Each tab carries the
key (:class:`~dynamat.gui.widgets.plotting.ColorByLegend`).  Values of a
curve, the strain rate included, are taken over the test's assessment
window, so the colors follow the table's Strain Rate column; until
2026-12-15 they averaged the unloading in as well.

Selecting a manifest row highlights that test across all three
preview tabs — the selected curve is drawn last at full opacity and
every other test dims to :data:`_DIM_ALPHA` while keeping its color, so
the key stays meaningful during inspection.  This mirrors the table-plot
pair idiom established on Page 6 (:mod:`.residual_overlay_page`), except the plot keeps the
full population rather than re-rendering a single test.

The manifest's Include column is a checkbox: unchecking a row drops
that test from the training set without touching the gates.  This is
the manual counterpart to DQV gating — the gates encode what is
*unusable*, the checkboxes what the operator chooses not to use.
Toggling re-derives ``state.dataset`` from the pristine load through
:meth:`CalibrationDataset.with_exclusions`, so the normalisation
ranges follow the surviving tests and every downstream page sees only
the kept set.  Gate-excluded rows are locked: their arrays were never
loaded, and overturning a gate belongs on Page 1.  So is every row while
a saved run is browsed (view mode).  The resulting URI
set is recorded as ``dyn:hasExcludedTest`` and replayed on
Load / Fork / Continue.

The Validation column holds a test out of training without excluding
it: the test leaves the training set (and the normalisation ranges)
through :meth:`CalibrationDataset.with_validation_set`, and the
assessors score the card on it.  Its Include box is cleared and locked
while it is held out; unchecking Validation puts it back in training.
Held-out tests are drawn dashed.  The set is recorded as
``dyn:hasValidationSet`` and replayed like the exclusions.

Ontology Terms
--------------
Properties:
- ``dyn:hasExcludedTest`` — the manual exclusion set, written on the
  run's ``dyn:CalibrationConfig`` from this page's checkboxes
- ``dyn:hasValidationSet`` — the held-out tests, from the Validation
  checkboxes
- ``dyn:Metric_FBC_Plateau`` — the DQV metric shown in the FBC column
- ``dyn:hasStressDropFraction``, ``dyn:hasMinStressThreshold``,
  ``dyn:hasMinStrainThreshold``, ``dyn:hasEquilibriumGatedStart`` —
  data-window knobs threaded into the loader worker

Reads from :class:`CalibrationState`:

- ``material_uri``
- ``quality_measurement_criteria``
- ``batch_uris``
- ``excluded_test_uris`` and ``validation_test_uris`` (re-applied to a
  fresh load)

Writes:

- ``dataset`` (set by the worker on success, re-derived on every
  Include or Validation toggle)
- ``excluded_test_uris``
- ``validation_test_uris``
"""

import logging

import numpy as np
from PyQt6.QtWidgets import (
    QVBoxLayout, QLabel, QPushButton,
    QHBoxLayout, QTableWidget, QTableWidgetItem,
    QAbstractItemView, QSplitter, QWidget, QTabWidget,
)
from PyQt6.QtCore import Qt

from ....base.base_wizard_page import BaseWizardPage
from ......ontology.payload_checksum import DIFFERS, shorten_names
from ......ontology.query.comparison_fields import (
    MEAN_STRAIN_RATE,
    curve_values,
    differing_fields,
    record_values,
)
from ....plotting import ColorByCombo, ColorByLegend, field_colors
from ....plotting.color_by import CATEGORY_COLORS
from ..constants import DYN_NS
from ..workers.data_loader_worker import DataLoaderWorker

logger = logging.getLogger(__name__)

# Trace styling for the manifest-selection highlight.  Applied only
# while a row is selected; with no selection every test keeps the
# per-plot base linewidth / alpha.
_HIGHLIGHT_LINEWIDTH = 2.5   # selected test — thick enough to read over the population
_DIM_LINEWIDTH = 0.8         # every other test
_DIM_ALPHA = 0.20            # low enough to recede, high enough to keep the color legible
_DIM_GRAY_ALPHA = 0.12       # excluded preamble / tail on a dimmed test (Loading Windows tab)

# Manifest column carrying the Include checkbox.  Toggling it drops the
# test from the training set; every other column is display-only.
_COL_INCLUDE = 4
# Manifest column carrying the Validation checkbox: holds the test out of
# training to score the card on.
_COL_VALIDATION = 5
# Manifest column carrying the exclusion reason, rewritten in place when
# a checkbox toggles so the table never has to be rebuilt mid-edit.
_COL_REASON = 6
# Line style of a held-out (validation) test's curves.
_VALIDATION_LINESTYLE = "--"

# How the "settings changed" message names each loader setting.
_SETTING_LABELS = {
    "material_uri": "material",
    "batch_uris": "specimen batches",
    "quality_measurement_criteria": "metric gates",
    "stress_drop_fraction": "loading window drop fraction",
    "min_stress_threshold": "minimum stress",
    "min_strain_threshold": "minimum strain",
    "equilibrium_gated_start": "start at equilibrium",
}


class DatasetExplorationPage(BaseWizardPage):
    """Loads the calibration dataset and previews it.

    The gates and filter come from :class:`DQVSetupPage` via state;
    the user iterates by clicking Back + adjusting gates, then
    returning here and clicking Load Data again.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Dataset Exploration")
        self.setSubTitle(
            "Load the calibration tests under the gates from the previous "
            "page, then review which tests are included or excluded."
        )

        self._load_btn: QPushButton | None = None
        self._manifest_table: QTableWidget | None = None
        self._summary_label: QLabel | None = None
        self._selection_label: QLabel | None = None
        self._gate_summary_label: QLabel | None = None
        # Manifest entries parallel to table rows, so the selection
        # handler resolves a row index without re-reading cell text.
        # Valid only while sorting stays disabled on the table.
        self._manifest_cache: list = []
        # Dataset the current table + plots were rendered from.  The
        # selection handler redraws from this rather than
        # ``state.dataset`` so the plots can never disagree with the
        # manifest rows the user is clicking.  Equal to ``state.dataset``
        # — the *derived* dataset, with the user's exclusions applied.
        # Its ``as_loaded`` is the pristine load every toggle re-derives
        # from: the dataset carries it, so it can be neither lost nor
        # another load's when the page is re-entered or the launcher
        # swaps in a past run.
        self._rendered_dataset = None
        # ``test_id`` of the manifest row currently selected, or None.
        # Consumed by :meth:`_render_plots` to pick per-trace styling.
        self._highlight_test_id: str | None = None
        # Guards the selection handler while the table is being
        # repopulated — ``setRowCount(0)`` emits ``currentCellChanged``
        # with a -1 row, which would otherwise re-render mid-populate.
        self._populating = False
        # Three preview plots keyed by purpose; populated by
        # :meth:`_render_plots` once a dataset loads.
        self._plots: dict = {}
        # The key to the colors under each plot, by the same name.
        self._legends: dict[str, ColorByLegend] = {}
        # What the curves are colored by, and the tests its values belong
        # to: every loaded one, so a choice survives the Include toggles.
        self._color_combo: ColorByCombo | None = None
        self._color_tests: list[str] = []
        self._worker: DataLoaderWorker | None = None

    def _view_mode_protected_buttons(self) -> list[QPushButton]:
        """Hide the Load Data button when browsing a past run.

        The dataset is already materialised on ``state.dataset`` by
        the wizard launcher before view mode engages — re-running the
        loader would clobber it.
        """
        return [self._load_btn] if self._load_btn is not None else []

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        # Horizontal split: data controls + manifest on the left,
        # stress-strain plot on the right.  The plot benefits from the
        # wider half of the pane; the manifest scrolls in both axes once
        # populated.  User can drag the splitter to rebalance.
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: gate summary + load button + manifest table ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        # Gate summary header (read-only echo of Page 1's settings so
        # the user can see what's about to be applied before clicking Load)
        self._gate_summary_label = QLabel("No gates configured yet")
        self._gate_summary_label.setStyleSheet("color: gray; font-style: italic;")
        self._gate_summary_label.setWordWrap(True)
        lp.addWidget(self._gate_summary_label)

        # Load button
        self._load_btn = QPushButton("Load Data")
        self._load_btn.setToolTip("Load tests matching the gates from the previous page.")
        self._load_btn.clicked.connect(self._on_load_data)
        lp.addWidget(self._load_btn)

        # Test manifest
        table_group = self._create_group_box("Discovered Tests")
        tg = QVBoxLayout(table_group)

        self._manifest_table = QTableWidget(0, 7)
        self._manifest_table.setHorizontalHeaderLabels([
            "Test ID", "Specimen", "Strain Rate", "FBC", "Include", "Validation", "Reason",
        ])
        # Let columns keep their natural width so the horizontal
        # scrollbar appears when the total exceeds the pane width —
        # otherwise the last column stretches to fill and long IDs get
        # truncated rather than scrollable.
        self._manifest_table.horizontalHeader().setStretchLastSection(False)
        self._manifest_table.setHorizontalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self._manifest_table.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self._manifest_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._manifest_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._manifest_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._manifest_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._manifest_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        # ``currentCellChanged`` also fires for column-only moves; the
        # handler filters those out (same guard as Pages 6 and 11).
        self._manifest_table.currentCellChanged.connect(self._on_manifest_row_changed)
        self._manifest_table.itemChanged.connect(self._on_include_toggled)
        tg.addWidget(self._manifest_table, stretch=1)

        # Selection info strip — Page 6 idiom.  Light gray italic while
        # nothing is selected, plain white once a row lands (the wizard
        # runs against a dark panel where black text washes out).
        self._selection_label = QLabel("Selected: —")
        self._selection_label.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 4px;"
        )
        self._selection_label.setWordWrap(True)
        tg.addWidget(self._selection_label)

        self._summary_label = QLabel("No data loaded")
        self._summary_label.setStyleSheet("color: gray;")
        self._summary_label.setWordWrap(True)
        tg.addWidget(self._summary_label)
        lp.addWidget(table_group, stretch=1)

        splitter.addWidget(left_pane)

        # ── Right pane: three preview plots in a tab widget ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Color by"))
        self._color_combo = ColorByCombo()
        self._color_combo.fieldChanged.connect(self._on_color_field_changed)
        color_row.addWidget(self._color_combo)
        color_row.addStretch(1)
        rp.addLayout(color_row)

        plot_tabs = QTabWidget()
        # Each tab stacks the plot on top of the key to its colors; tab
        # 3's caption also explains the gray segments.
        self._plots["stress_strain"], self._legends["stress_strain"] = self._add_plot_tab(
            plot_tabs, "Stress-Strain",
        )
        self._plots["adiabatic"], self._legends["adiabatic"] = self._add_plot_tab(
            plot_tabs, "Adiabatic Heating",
        )
        self._plots["loading_windows"], self._legends["loading_windows"] = self._add_plot_tab(
            plot_tabs, "Loading Windows",
            caption="Light gray = excluded · Color = used for training · Dashed = validation set",
        )
        rp.addWidget(plot_tabs, stretch=1)

        splitter.addWidget(right_pane)

        # Default split: roughly 40 % manifest / 60 % plot.  setSizes
        # is the initial geometry; setStretchFactor governs how extra
        # space is distributed when the parent grows.
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([400, 600])

        self._add_status_area()

    def initializePage(self) -> None:
        super().initializePage()
        self._refresh_gate_summary()
        # If the dataset was loaded previously and the user just clicked
        # Back+Next without changing anything on Page 1, the manifest is
        # still valid — render it.
        if self.state.has_dataset():
            self._render_dataset(self.state.dataset)
            stale = self._stale_settings_text()
            if stale:
                self.set_status(
                    f"Settings changed since this load ({stale}). "
                    "Click Load Data to apply them.",
                    is_error=True,
                )

    def _stale_settings_text(self) -> str:
        """Name the settings edited since the dataset was loaded.

        Returns
        -------
        str
            Comma-separated, with the old and new value of a number or a
            switch; empty when the dataset is current.  Always empty in
            view mode: a saved run is shown as it was calibrated, and its
            Load Data button is hidden.
        """
        if self._view_mode_active:
            return ""
        bits = []
        for key, (loaded, now) in self.state.settings_changed_since_load().items():
            label = _SETTING_LABELS[key]
            if isinstance(now, bool):
                label += f" {'on' if loaded else 'off'} -> {'on' if now else 'off'}"
            elif isinstance(now, float):
                label += f" {loaded:g} -> {now:g}"
            bits.append(label)
        return ", ".join(bits)

    def _refresh_gate_summary(self) -> None:
        """Update the gate-summary header from the state Page 1 just populated."""
        if not self.state.material_uri:
            self._gate_summary_label.setText("No material selected.")
            self._load_btn.setEnabled(False)
            return

        self._load_btn.setEnabled(True)
        n_qm = len(self.state.quality_measurement_criteria or {})
        n_methods = len(self.state.selected_method_uris or [])

        bits = [f"Material: {self.state.material_name or self.state.material_uri}"]
        if n_methods:
            bits.append(f"{n_methods} manufacturing method(s)")
        if n_qm:
            bits.append(f"{n_qm} metric gate(s)")
        self._gate_summary_label.setText("  •  ".join(bits))

    def _on_load_data(self) -> None:
        """Kick off the background loader using Page 1's gate configuration."""
        if not self.state.material_uri:
            self.show_warning(
                "No Material",
                "Go back to the DQV Setup page and select a material.",
            )
            return

        self._load_btn.setEnabled(False)
        self.show_progress(indeterminate=True)
        self.set_status("Loading data...")

        # Material, filters and data window, from Page 1.  A setting left
        # unset is ``None``: the loader uses its declared default.
        self._worker = DataLoaderWorker(
            self.ontology_manager,
            **self.state.dataset_request(),
            model_family=self.state.model_family,
            bounds_uri=self.state.selected_bounds_uri,
            parent=self,
        )
        self._worker.finished_ok.connect(self._on_data_loaded)
        self._worker.finished_error.connect(self._on_data_error)
        self._worker.status.connect(lambda msg: self.set_status(msg))
        self._worker.start()

    def _on_data_loaded(self, dataset) -> None:
        """Loader succeeded — stash + render.

        Any manual exclusions and validation set already on state are
        re-applied to the fresh load.  Reloading after a gate tweak is an edit to the
        *gates*, so silently re-admitting tests the user had deliberately
        unchecked would undo a separate decision.  URIs that no longer
        match a discovered test (the batch filter narrowed, a gate now
        rejects them) are ignored rather than failing the load.
        """
        self.hide_progress()
        self._load_btn.setEnabled(True)
        derived = dataset.with_exclusions(self.state.excluded_test_uris).with_validation_set(
            self.state.validation_test_uris)
        self.state.dataset = derived
        self._render_dataset(derived)

        self.set_status(
            f"Loaded {len(derived.tests)} tests for {self.state.material_name}"
        )

    def _on_data_error(self, error_msg: str) -> None:
        """Loader failed — surface error + leave manifest/plot intact."""
        self.hide_progress()
        self._load_btn.setEnabled(True)
        self.show_error("Data Loading Error", "Failed to load calibration data.", error_msg)

    def _render_dataset(self, dataset) -> None:
        """Populate the manifest table + stress-strain preview from a dataset.

        Drops any previous row highlight — the incoming manifest may
        not contain the previously selected test (the user typically
        arrives here after changing gates on Page 1).

        Parameters
        ----------
        dataset : CalibrationDataset
            The *derived* dataset (manual exclusions already applied) —
            not the pristine loader output.  Its manifest is what the
            rows are built from, so the checkboxes reflect the exclusion
            state rather than the gate result alone.
        """
        self._reset_selection()
        self._rendered_dataset = dataset
        self._manifest_cache = list(dataset.manifest)
        checkable = self._reinstatable_test_uris()
        self._populating = True
        self._manifest_table.setRowCount(0)
        for entry in dataset.manifest:
            row = self._manifest_table.rowCount()
            self._manifest_table.insertRow(row)
            self._manifest_table.setItem(row, 0, QTableWidgetItem(entry.test_id))
            self._manifest_table.setItem(row, 1, QTableWidgetItem(entry.specimen_id))
            rate_str = f"{entry.strain_rate_mean:.0f}" if entry.strain_rate_mean else "—"
            self._manifest_table.setItem(row, 2, QTableWidgetItem(rate_str))
            fbc_val = (entry.dqv_metrics or {}).get(f"{DYN_NS}Metric_FBC_Plateau")
            fbc_str = f"{fbc_val:.3f}" if fbc_val is not None else "—"
            self._manifest_table.setItem(row, 3, QTableWidgetItem(fbc_str))
            self._manifest_table.setItem(
                row, _COL_INCLUDE,
                self._build_include_item(entry, entry.test_uri in checkable),
            )
            self._manifest_table.setItem(
                row, _COL_VALIDATION,
                self._build_validation_item(entry, entry.test_uri in checkable),
            )
            self._manifest_table.setItem(
                row, _COL_REASON, QTableWidgetItem(entry.exclusion_reason or ""),
            )
        self._manifest_table.resizeColumnsToContents()
        self._populating = False

        self._refresh_summary(dataset)
        self._offer_color_fields(dataset)
        self._render_plots(dataset)

    def _reinstatable_test_uris(self) -> set:
        """URIs the user may toggle.

        Exactly the tests the pristine load holds.  Everything else — a
        DQV-gate rejection, a missing CSV, a test outside the batch
        filter — is locked: those rows are not the operator's call to
        overturn, and the arrays to reinstate them were never loaded.

        Returns
        -------
        set of str
            Empty in view mode: a saved run is shown with the tests it was
            calibrated on, which its results belong to.
        """
        if self._view_mode_active:
            return set()
        return {t.test_uri for t in self._rendered_dataset.as_loaded.tests}

    @classmethod
    def _build_include_item(cls, entry, checkable: bool) -> QTableWidgetItem:
        """Build the Include cell for one manifest row.

        See :meth:`_style_include_item`, which a toggle reapplies in place.

        Returns
        -------
        QTableWidgetItem
            Checked when the test is in the training set.
        """
        item = QTableWidgetItem()
        cls._style_include_item(item, entry, checkable)
        return item

    @staticmethod
    def _style_include_item(item: QTableWidgetItem, entry, checkable: bool) -> None:
        """Set the Include cell's check state, lock and tooltip for one row.

        Parameters
        ----------
        entry : TestManifestEntry
            Row the cell belongs to.
        checkable : bool
            Whether the user may toggle this row (see
            :meth:`_reinstatable_test_uris`).  A locked row still shows
            its state as a checkbox — greyed rather than absent, so the
            column reads uniformly — but refuses the click and explains
            why on hover.  A held-out row is locked too, while it is held
            out.
        """
        # Back to the palette's text color: a restyle may follow a red one.
        item.setData(Qt.ItemDataRole.ForegroundRole, None)
        flags = item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable
        if checkable and entry.in_validation_set:
            item.setToolTip(
                "Held out for validation. Uncheck Validation to train on it."
            )
        elif checkable:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
            item.setToolTip("Uncheck to drop this test from the training set.")
        elif entry.included or entry.excluded_by_user or entry.in_validation_set:
            item.setToolTip(
                "A saved run is shown with the tests it was calibrated on. "
                "Fork it to change them."
            )
        else:
            item.setForeground(Qt.GlobalColor.red)
            item.setToolTip(
                "Excluded by the quality gates — adjust them on the DQV "
                "Setup page and reload rather than overriding here."
            )
        item.setFlags(flags)
        item.setCheckState(
            Qt.CheckState.Checked if entry.included else Qt.CheckState.Unchecked
        )

    @staticmethod
    def _build_validation_item(entry, checkable: bool) -> QTableWidgetItem:
        """Build the Validation cell for one manifest row.

        Parameters
        ----------
        entry : TestManifestEntry
            Row the cell belongs to.
        checkable : bool
            Whether the user may toggle this row, as for the Include cell.

        Returns
        -------
        QTableWidgetItem
            Checked when the test is held out as the validation set.
        """
        item = QTableWidgetItem()
        flags = item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable
        if checkable:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
            item.setToolTip(
                "Check to hold this test out of training and score the card "
                "on it (the validation set)."
            )
        item.setFlags(flags)
        item.setCheckState(
            Qt.CheckState.Checked if entry.in_validation_set else Qt.CheckState.Unchecked
        )
        return item

    def _refresh_summary(self, dataset) -> None:
        """Rewrite the included/excluded tally beneath the table.

        Splits the excluded count by cause: a gate rejection and a
        hand-drop mean different things to anyone reading the run back,
        and the operator should be able to see at a glance how much of
        the thinning was their own doing.  Then one line each for processed
        files that are not the ones their test was saved with, and for a
        reopened run's input files that changed since.
        """
        n_total = len(dataset.manifest)
        n_included = len(dataset.tests)
        n_manual = sum(1 for e in dataset.manifest if e.excluded_by_user)
        n_held = len(dataset.validation_tests)
        n_gated = n_total - n_included - n_manual - n_held

        bits = [f"{n_included} tests included"]
        if n_held:
            bits.append(f"{n_held} held out for validation")
        if n_gated:
            bits.append(f"{n_gated} excluded by gates")
        if n_manual:
            bits.append(f"{n_manual} excluded by you")
        lines = [f"{', '.join(bits)} ({n_total} total)"]
        # An included test whose whole window is gated away gives the fit
        # and the trainer nothing; say so, the table still shows it checked.
        empty = [t.test_id for t in dataset.tests if not np.any(t.w_point > 0)]
        if empty:
            lines.append(f"{len(empty)} included but with no points in the loading window: {', '.join(empty)}")
        changed = [t.specimen_id for t in dataset.tests if t.file_status == DIFFERS]
        if changed:
            lines.append(f"{len(changed)} processed files changed after their test was saved: "
                         f"{shorten_names(changed)}")
        if self.state.input_check is not None:      # opened from a saved run
            lines.append(self.state.input_check.summary())
        self._summary_label.setText("\n".join(lines))
        self._summary_label.setStyleSheet(
            "color: green;" if n_included > 0 else "color: red;"
        )

    # ------------------------------------------------------------------
    # Manual exclusion
    # ------------------------------------------------------------------

    def _on_include_toggled(self, item) -> None:
        """Re-derive the dataset when the user toggles an Include checkbox.

        ``itemChanged`` fires for every cell write, including the ones
        :meth:`_render_dataset` and :meth:`_apply_exclusions` make
        themselves — hence the ``_populating`` guard and the column
        filter.  Without them the first toggle would recurse through the
        re-render.

        Parameters
        ----------
        item : QTableWidgetItem
            The changed cell.  Ignored unless it is an Include or a
            Validation cell.  Unchecking Validation puts the test back in
            training, so its Include box is checked first.
        """
        if self._populating or item.column() not in (_COL_INCLUDE, _COL_VALIDATION):
            return
        if item.column() == _COL_VALIDATION and item.checkState() == Qt.CheckState.Unchecked:
            include = self._manifest_table.item(item.row(), _COL_INCLUDE)
            if include is not None:
                self._populating = True
                include.setCheckState(Qt.CheckState.Checked)
                self._populating = False
        self._apply_exclusions()

    def _apply_exclusions(self) -> None:
        """Re-derive ``state.dataset`` from the pristine load + the checkboxes.

        Always re-derives from the pristine load rather than from the
        currently rendered dataset, so a re-checked test comes back with
        its arrays intact and the normalisation ranges land where a fresh
        load of the same test set would put them.

        The table is *not* rebuilt: rows keep their order and the reason
        cells are rewritten in place.  Rebuilding mid-edit would reset
        the selection and fight the click that triggered this.
        """
        held_out = self._collect_checked_uris(_COL_VALIDATION)
        excluded = [uri for uri in self._collect_excluded_uris() if uri not in held_out]
        self.state.excluded_test_uris = excluded or None
        self.state.validation_test_uris = held_out or None
        derived = self._rendered_dataset.as_loaded.with_exclusions(
            excluded).with_validation_set(held_out)
        # A model change that found no bounds dropped the dataset from the
        # state until the next load; a toggle must not bring it back.
        if self.state.has_dataset():
            self.state.dataset = derived
        self._rendered_dataset = derived
        self._manifest_cache = list(derived.manifest)

        checkable = self._reinstatable_test_uris()
        self._populating = True
        for row, entry in enumerate(derived.manifest):
            reason_item = self._manifest_table.item(row, _COL_REASON)
            if reason_item is not None:
                reason_item.setText(entry.exclusion_reason or "")
            include = self._manifest_table.item(row, _COL_INCLUDE)
            if include is not None:
                self._style_include_item(include, entry, entry.test_uri in checkable)
        self._populating = False

        self._refresh_summary(derived)
        if self._highlight_test_id is not None:
            for entry in derived.manifest:
                if entry.test_id == self._highlight_test_id:
                    self._update_selection_label(entry)
                    break
        self._render_plots(derived)

    def _collect_excluded_uris(self) -> list[str]:
        """Read the unchecked, user-togglable rows out of the table.

        Locked rows are skipped: they are already absent from the
        pristine included set, so listing them would pad
        ``dyn:hasExcludedTest`` with tests the gates had rejected anyway
        and blur the distinction the predicate exists to record.

        Returns
        -------
        list of str
            Test URIs to drop, in manifest order.  A held-out row's
            Include box is unchecked too; the caller leaves those out.
        """
        checkable = self._reinstatable_test_uris()
        excluded = []
        for row, entry in enumerate(self._manifest_cache):
            if entry.test_uri not in checkable:
                continue
            item = self._manifest_table.item(row, _COL_INCLUDE)
            if item is not None and item.checkState() == Qt.CheckState.Unchecked:
                excluded.append(entry.test_uri)
        return excluded

    def _collect_checked_uris(self, column: int) -> list[str]:
        """Read the checked, user-togglable rows of *column* out of the table.

        Returns
        -------
        list of str
            Test URIs, in manifest order.
        """
        checkable = self._reinstatable_test_uris()
        checked = []
        for row, entry in enumerate(self._manifest_cache):
            if entry.test_uri not in checkable:
                continue
            item = self._manifest_table.item(row, column)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                checked.append(entry.test_uri)
        return checked

    # ------------------------------------------------------------------
    # Selection → highlight
    # ------------------------------------------------------------------

    def _on_manifest_row_changed(
        self,
        current_row: int,
        current_col: int,
        previous_row: int,
        previous_col: int,
    ) -> None:
        """Highlight the selected test across all three preview tabs.

        ``currentCellChanged`` fires for column-only moves too; those
        are ignored so header clicks and left/right arrow navigation
        within a row don't trigger a redraw.  Excluded tests are
        absent from ``dataset.tests``, so selecting one clears the
        highlight rather than dimming every curve with nothing lit —
        the info strip says why.

        Parameters
        ----------
        current_row, current_col : int
            Cell the selection moved to; ``-1`` when the table cleared.
        previous_row, previous_col : int
            Cell the selection moved from.
        """
        if self._populating or current_row == previous_row:
            return
        if current_row < 0:
            self._reset_selection()
        else:
            try:
                entry = self._manifest_cache[current_row]
            except IndexError:
                return
            self._highlight_test_id = entry.test_id
            self._update_selection_label(entry)
        if self._rendered_dataset is not None:
            self._render_plots(self._rendered_dataset)

    def _reset_selection(self) -> None:
        """Drop the active highlight and return the info strip to its idle look."""
        self._highlight_test_id = None
        if self._selection_label is not None:
            self._selection_label.setText("Selected: —")
            self._selection_label.setStyleSheet(
                "color: #cccccc; font-style: italic; padding: 4px;"
            )

    def _update_selection_label(self, entry) -> None:
        """Describe the selected manifest row beneath the table.

        Parameters
        ----------
        entry : ManifestEntry
            Row the user just selected.  Excluded entries append the
            loader's exclusion reason so a dead highlight is explained
            rather than silent.
        """
        if self._selection_label is None:
            return
        bits = [f"Selected: {entry.test_id}"]
        if entry.strain_rate_mean:
            bits.append(f"rate={entry.strain_rate_mean:.0f}/s")
        if entry.included:
            bits.append("included")
        elif entry.in_validation_set:
            bits.append("held out for validation (dashed)")
        else:
            reason = entry.exclusion_reason or "gate failure"
            bits.append(f"excluded — not plotted ({reason})")
        self._selection_label.setText("  •  ".join(bits))
        self._selection_label.setStyleSheet("color: white; padding: 4px;")

    def _trace_style(
        self,
        test_id: str,
        base_linewidth: float,
        base_alpha: float,
    ) -> tuple[float, float]:
        """Resolve linewidth / alpha for one trace under the active highlight.

        Parameters
        ----------
        test_id : str
            Test the trace belongs to.
        base_linewidth, base_alpha : float
            Styling the tab uses when no row is selected.

        Returns
        -------
        tuple of float
            ``(linewidth, alpha)`` — the base pair when nothing is
            highlighted, thickened at full opacity for the selected
            test, dimmed otherwise.  Color is left to the caller so
            its meaning survives dimming.
        """
        if self._highlight_test_id is None:
            return base_linewidth, base_alpha
        if test_id == self._highlight_test_id:
            return _HIGHLIGHT_LINEWIDTH, 1.0
        return _DIM_LINEWIDTH, _DIM_ALPHA

    def _add_plot_tab(
        self,
        tabs: QTabWidget,
        name: str,
        caption: str | None = None,
    ) -> tuple:
        """Build a tab containing a plot stacked on top of the key to its colors.

        Parameters
        ----------
        tabs : QTabWidget
            Parent tab widget the new tab is added to.
        name : str
            Tab label.
        caption : str or None, optional
            Optional text to the left of the key (used on the Loading
            Windows tab to explain the gray segments).

        Returns
        -------
        tuple
            ``(plot_widget, legend_widget)`` — both stored on
            :attr:`_plots` and :attr:`_legends` by the caller.
        """
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(2, 2, 2, 2)
        container_layout.setSpacing(4)
        plot = self._create_plot(layout=container_layout, label=name)
        legend = ColorByLegend(caption=caption, parent=container)
        container_layout.addWidget(legend)
        tabs.addTab(container, name)
        return plot, legend

    def _offer_color_fields(self, dataset) -> None:
        """List what the loaded tests can be colored by; strain rate first.

        Parameters
        ----------
        dataset : CalibrationDataset
            The rendered dataset.  The pristine load it came from is read
            instead, so an Include toggle changes neither the list nor a
            category's color.
        """
        tests = dataset.as_loaded.tests
        self._color_tests = [test.test_uri for test in tests]
        om = self.ontology_manager
        records = [
            record_values(om, om.graph, test.test_uri, test.specimen_uri)
            | curve_values(test.stress, test.strain, test.strain_rate, test.assessment_mask)
            for test in tests
        ]
        self._color_combo.set_fields(
            differing_fields(
                om, records, max_categories=len(CATEGORY_COLORS), always=[MEAN_STRAIN_RATE]),
            default=MEAN_STRAIN_RATE,
        )

    def _on_color_field_changed(self) -> None:
        if self._rendered_dataset is not None:
            self._render_plots(self._rendered_dataset)

    def _render_plots(self, dataset) -> None:
        """Populate the three preview tabs from a loaded dataset.

        Re-run in full on every manifest-row change: the plot widgets
        expose no per-trace restyle across both backends, so the
        highlight is applied by clearing and re-adding with different
        linewidth / alpha.  Traces are emitted in
        :attr:`_highlight_test_id`-last order because ``add_trace``
        takes no ``zorder`` — call order is draw order.  A curve is named
        after its test and the value it is colored by, so a data export
        carries what the colors stood for.  Held-out (validation) tests are
        drawn after the training tests, dashed.
        """
        tests = [*dataset.tests, *dataset.validation_tests]
        held = {t.test_uri for t in dataset.validation_tests}
        for plot in self._plots.values():
            if plot:
                plot.clear()
        if not tests:
            return

        # An excluded test can be selected in the manifest but has no
        # curve here; treat that as "no highlight" so the population
        # renders normally instead of dimming every trace at once.
        if self._highlight_test_id is not None:
            if self._highlight_test_id not in {t.test_id for t in tests}:
                self._highlight_test_id = None

        # A number's scale spans the curves drawn, not every loaded test.
        field = self._color_combo.field().among(
            [self._color_tests.index(test.test_uri) for test in tests])
        colors = field_colors(field)
        labels = [
            field.tag(test.test_id, i) + (" (validation)" if test.test_uri in held else "")
            for i, test in enumerate(tests)
        ]
        styles = [_VALIDATION_LINESTYLE if t.test_uri in held else "-" for t in tests]

        # Stable sort on a False/True key: dimmed tests keep their
        # original order and the highlighted one moves to the end.
        draw_order = sorted(
            range(len(tests)),
            key=lambda i: tests[i].test_id == self._highlight_test_id,
        )

        for legend in self._legends.values():
            legend.show_field(field)

        # 1. Stress-Strain
        p1 = self._plots.get("stress_strain")
        if p1:
            for i in draw_order:
                test, c = tests[i], colors[i]
                lw, alpha = self._trace_style(test.test_id, 1.2, 0.85)
                p1.add_trace(
                    test.strain, test.stress,
                    label=labels[i], color=c,
                    linewidth=lw, alpha=alpha, linestyle=styles[i],
                )
            p1.set_xlabel("True Strain")
            p1.set_ylabel("True Stress (MPa)")
            p1.set_title(f"Stress-Strain by {field.name}")
            p1.enable_grid()
            p1.refresh()

        # 2. Adiabatic Heating Coverage (T* vs strain)
        p2 = self._plots.get("adiabatic")
        if p2:
            for i in draw_order:
                test, c = tests[i], colors[i]
                if getattr(test, "T_star", None) is None:
                    continue
                lw, alpha = self._trace_style(test.test_id, 1.0, 0.85)
                p2.add_trace(
                    test.strain, test.T_star,
                    label=labels[i], color=c,
                    linewidth=lw, alpha=alpha, linestyle=styles[i],
                )
            p2.set_xlabel("True Strain")
            p2.set_ylabel("T* (homologous temperature)")
            p2.set_title("Adiabatic Heating Coverage")
            p2.enable_grid()
            p2.refresh()

        # 3. Loading Windows — the caption beneath the plot explains
        # the gray segments.
        p3 = self._plots.get("loading_windows")
        if p3:
            for i in draw_order:
                test, c = tests[i], colors[i]
                strain = test.strain
                stress = test.stress
                n = len(stress)
                # Bound the highlighted slice by w_point, the mask the
                # trainer and fit actually consume — not loading_start /
                # loading_end, which the loader fixes before applying the
                # min-stress / min-strain gates and never updates.  Using
                # the raw bounds drew the window as if the gates were not
                # set.  With the gates disabled the two coincide.
                in_window = np.flatnonzero(np.asarray(test.w_point) > 0)

                lw, alpha = self._trace_style(test.test_id, 1.3, 0.9)
                # The gray preamble / tail dims with its own test so a
                # highlighted window isn't buried under the excluded
                # segments of every other curve.
                gray_alpha = (
                    _DIM_GRAY_ALPHA
                    if (self._highlight_test_id is not None
                        and test.test_id != self._highlight_test_id)
                    else 0.6
                )

                # The gates left this test nothing: all of it is excluded.
                if not in_window.size:
                    p3.add_trace(
                        strain, stress,
                        color="lightgrey", linewidth=0.8, alpha=gray_alpha,
                    )
                    continue
                i_s, i_e = int(in_window[0]), int(in_window[-1])

                # Excluded preamble + tail in gray (drawn first so the
                # loading window slice paints on top)
                if i_s > 0:
                    p3.add_trace(
                        strain[: i_s + 1], stress[: i_s + 1],
                        color="lightgrey", linewidth=0.8, alpha=gray_alpha,
                    )
                if i_e < n - 1:
                    p3.add_trace(
                        strain[i_e:], stress[i_e:],
                        color="lightgrey", linewidth=0.8, alpha=gray_alpha,
                    )

                # Loading-window slice in the test's color
                p3.add_trace(
                    strain[i_s : i_e + 1], stress[i_s : i_e + 1],
                    label=labels[i], color=c,
                    linewidth=lw, alpha=alpha, linestyle=styles[i],
                )
            p3.set_xlabel("True Strain")
            p3.set_ylabel("True Stress (MPa)")
            p3.set_title("Loading Windows")
            p3.enable_grid()
            p3.refresh()

    def _clear_display(self) -> None:
        """Reset display when the wizard restarts."""
        self._reset_selection()
        self._manifest_cache = []
        self._rendered_dataset = None
        if self._manifest_table:
            self._populating = True
            self._manifest_table.setRowCount(0)
            self._populating = False
        if self._summary_label:
            self._summary_label.setText("No data loaded")
            self._summary_label.setStyleSheet("color: gray;")
        if self._color_combo:
            self._color_combo.set_fields([])
        for legend in self._legends.values():
            legend.show_field(None)
        for plot in self._plots.values():
            if plot:
                plot.clear()

    def validatePage(self) -> bool:
        """Require dataset loaded + at least one included test before advancing.

        An empty training set is reported against its actual cause: the
        remedy for "the gates rejected everything" is on the previous
        page, but the remedy for "you unchecked everything" is right
        here, and pointing the user at the wrong one wastes a round trip.

        A dataset loaded under other settings is blocked too: the next
        pages would compute on the old window and the export record the
        new one.
        """
        if not self.state.has_dataset():
            self.show_warning("No Data", "Please load experiment data before continuing.")
            return False

        stale = self._stale_settings_text()
        if stale:
            self.show_warning(
                "Settings Changed",
                "These settings changed after the data was loaded, so the "
                f"loaded tests do not use them yet:\n\n{stale}\n\n"
                "Click Load Data to apply them.",
            )
            return False

        if len(self.state.dataset.tests) == 0:
            if self.state.excluded_test_uris or self.state.validation_test_uris:
                self.show_warning(
                    "No Tests",
                    "Every remaining test has been unchecked or held out for "
                    "validation. Train on at least one test to continue.",
                )
            else:
                self.show_warning(
                    "No Tests",
                    "No tests passed quality gates. Go back to DQV Setup and "
                    "adjust thresholds, then reload.",
                )
            return False

        return True
