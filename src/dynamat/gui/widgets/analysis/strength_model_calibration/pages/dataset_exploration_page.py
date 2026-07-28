"""Dataset Exploration Page — Load calibration data, preview, summarise.

Page 2 of the Strength-Model Calibration Wizard.  Consumes the filter +
gate state populated by :class:`DQVSetupPage`, calls the data-loader
worker, and renders the loaded :class:`CalibrationDataset` as a
horizontal split: Load Data + manifest table on the left, three
preview tabs on the right (Stress-Strain by Strain Rate, Adiabatic
Heating Coverage, Loading Windows).  Each preview tab carries a
:class:`~dynamat.gui.widgets.plotting.ColormapLegend` strip so the
rate-encoding is visible without inflating the plot title.  Going
Back to Page 1 preserves all gate / filter selections; clicking Load
Data re-runs the loader with whatever Page 1 currently holds.

Reads from :class:`CalibrationState`:

- ``material_uri``
- ``quality_measurement_criteria``
- ``quality_assessment_criteria``
- ``batch_uris``

Writes:

- ``dataset`` (set by the worker on success)
"""

import logging

from PyQt6.QtWidgets import (
    QVBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem,
    QAbstractItemView, QSplitter, QWidget, QTabWidget,
)
from PyQt6.QtCore import Qt

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import ColormapLegend
from ..constants import DYN_NS
from ..workers.data_loader_worker import DataLoaderWorker

logger = logging.getLogger(__name__)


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
        self._gate_summary_label: QLabel | None = None
        # Three preview plots keyed by purpose; populated by
        # :meth:`_render_plots` once a dataset loads.
        self._plots: dict = {}
        # Companion :class:`ColormapLegend` for each rate-coded plot —
        # keyed by the same name as ``self._plots``.
        self._legends: dict = {}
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

        self._manifest_table = QTableWidget(0, 6)
        self._manifest_table.setHorizontalHeaderLabels([
            "Test ID", "Specimen", "Strain Rate", "FBC", "Included", "Reason",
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
        tg.addWidget(self._manifest_table, stretch=1)

        self._summary_label = QLabel("No data loaded")
        self._summary_label.setStyleSheet("color: gray;")
        tg.addWidget(self._summary_label)
        lp.addWidget(table_group, stretch=1)

        splitter.addWidget(left_pane)

        # ── Right pane: three preview plots in a tab widget ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        plot_tabs = QTabWidget()
        # Each tab is a QWidget that stacks the plot on top of a
        # :class:`ColormapLegend` (or a captioned one for tab 3 that
        # also explains the gray/coloured encoding).  Putting the
        # colormap in a legend widget — instead of in the plot title —
        # keeps the titles short and gives the user a visible colour
        # reference.
        self._plots["stress_strain"], self._legends["stress_strain"] = self._add_plot_tab(
            plot_tabs, "Stress-Strain (rate)",
        )
        self._plots["adiabatic"], self._legends["adiabatic"] = self._add_plot_tab(
            plot_tabs, "Adiabatic Heating",
        )
        self._plots["loading_windows"], self._legends["loading_windows"] = self._add_plot_tab(
            plot_tabs, "Loading Windows",
            caption="Gray = excluded · Color = used for training",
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

    def _refresh_gate_summary(self) -> None:
        """Update the gate-summary header from the state Page 1 just populated."""
        if not self.state.material_uri:
            self._gate_summary_label.setText("No material selected.")
            self._load_btn.setEnabled(False)
            return

        self._load_btn.setEnabled(True)
        n_qm = len(self.state.quality_measurement_criteria or {})
        n_qa = len(self.state.quality_assessment_criteria or {})
        n_methods = len(self.state.selected_method_uris or [])

        bits = [f"Material: {self.state.material_name or self.state.material_uri}"]
        if n_methods:
            bits.append(f"{n_methods} manufacturing method(s)")
        if n_qm:
            bits.append(f"{n_qm} metric gate(s)")
        if n_qa:
            bits.append(f"{n_qa} assessment gate(s)")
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

        # Pull the data-window thresholds out of the DQV Setup page's
        # CalibrationConfig form data (keyed by full ``dyn:`` URI).
        # Falling back to ``None`` lets the loader use its declared
        # default for each missing key — same behaviour the page had
        # before the data-window knobs landed on Page 1.
        cfg = self.state.calibration_config_form_data or {}
        DYN_PREFIX = f"{DYN_NS}"
        stress_drop = cfg.get(f"{DYN_PREFIX}hasStressDropFraction")
        min_stress = cfg.get(f"{DYN_PREFIX}hasMinStressThreshold")
        min_strain = cfg.get(f"{DYN_PREFIX}hasMinStrainThreshold")

        self._worker = DataLoaderWorker(
            self.ontology_manager,
            self.state.material_uri,
            model_family=self.state.model_family,
            quality_measurement_criteria=self.state.quality_measurement_criteria,
            quality_assessment_criteria=self.state.quality_assessment_criteria,
            stress_drop_fraction=stress_drop,
            min_stress_threshold=min_stress,
            min_strain_threshold=min_strain,
            batch_uris=self.state.batch_uris,
            parent=self,
        )
        self._worker.finished_ok.connect(self._on_data_loaded)
        self._worker.finished_error.connect(self._on_data_error)
        self._worker.status.connect(lambda msg: self.set_status(msg))
        self._worker.start()

    def _on_data_loaded(self, dataset) -> None:
        """Loader succeeded — stash + render."""
        self.hide_progress()
        self._load_btn.setEnabled(True)
        self.state.dataset = dataset
        self._render_dataset(dataset)

        n_included = len(dataset.tests)
        n_total = len(dataset.manifest)
        self.set_status(
            f"Loaded {n_included} tests for {self.state.material_name}"
        )

    def _on_data_error(self, error_msg: str) -> None:
        """Loader failed — surface error + leave manifest/plot intact."""
        self.hide_progress()
        self._load_btn.setEnabled(True)
        self.show_error("Data Loading Error", "Failed to load calibration data.", error_msg)

    def _render_dataset(self, dataset) -> None:
        """Populate the manifest table + stress-strain preview from a dataset."""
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
            included_item = QTableWidgetItem("Yes" if entry.included else "No")
            if not entry.included:
                included_item.setForeground(Qt.GlobalColor.red)
            self._manifest_table.setItem(row, 4, included_item)
            self._manifest_table.setItem(row, 5, QTableWidgetItem(entry.exclusion_reason or ""))
        self._manifest_table.resizeColumnsToContents()

        n_included = len(dataset.tests)
        n_total = len(dataset.manifest)
        self._summary_label.setText(
            f"{n_included} tests included, {n_total - n_included} excluded "
            f"({n_total} total)"
        )
        self._summary_label.setStyleSheet("color: green;" if n_included > 0 else "color: red;")

        self._render_plots(dataset)

    def _add_plot_tab(
        self,
        tabs: QTabWidget,
        name: str,
        caption: str | None = None,
    ) -> tuple:
        """Build a tab containing a plot stacked on top of a colormap legend.

        Parameters
        ----------
        tabs : QTabWidget
            Parent tab widget the new tab is added to.
        name : str
            Tab label.
        caption : str or None, optional
            Optional leading caption rendered to the left of the
            strain-rate colormap strip (used on the Loading Windows
            tab to label the gray/colored encoding).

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
        legend = ColormapLegend(
            cmap_name="plasma",
            quantity_label="Strain rate (/s)",
            value_format="{:.0f}",
            caption=caption,
            parent=container,
        )
        container_layout.addWidget(legend)
        tabs.addTab(container, name)
        return plot, legend

    @staticmethod
    def _rate_colors(rates: list[float]) -> list[str]:
        """Map a list of strain rates to plasma-colormap hex colours.

        Uses ``matplotlib.colormaps['plasma']`` (matplotlib is already a
        hard dependency for the GUI).  When all rates are equal the
        helper returns the colormap's midpoint for every test rather
        than dividing by zero.
        """
        import numpy as np
        from matplotlib import colormaps
        from matplotlib.colors import to_hex

        if not rates:
            return []
        cmap = colormaps['plasma']
        r_min, r_max = float(min(rates)), float(max(rates))
        span = r_max - r_min
        if span < 1e-10:
            return [to_hex(cmap(0.5))] * len(rates)
        return [to_hex(cmap((float(r) - r_min) / span)) for r in rates]

    def _render_plots(self, dataset) -> None:
        """Populate the three preview tabs from a loaded dataset."""
        import numpy as np

        tests = dataset.tests
        for plot in self._plots.values():
            if plot:
                plot.clear()
        if not tests:
            return

        mean_rates = [float(np.mean(np.abs(t.strain_rate))) for t in tests]
        colors = self._rate_colors(mean_rates)
        r_min, r_max = min(mean_rates), max(mean_rates)

        # Update colormap legend endpoints — all three tabs use the
        # same strain-rate encoding so the same range applies.
        for legend in self._legends.values():
            if legend is not None:
                legend.set_range(r_min, r_max)

        # 1. Stress-Strain by Strain Rate
        p1 = self._plots.get("stress_strain")
        if p1:
            for test, c in zip(tests, colors):
                p1.add_trace(
                    test.strain, test.stress,
                    label=test.test_id, color=c,
                    linewidth=1.2, alpha=0.85,
                )
            p1.set_xlabel("True Strain")
            p1.set_ylabel("True Stress (MPa)")
            p1.set_title("Stress-Strain by Strain Rate")
            p1.enable_grid()
            p1.refresh()

        # 2. Adiabatic Heating Coverage (T* vs strain)
        p2 = self._plots.get("adiabatic")
        if p2:
            for test, c in zip(tests, colors):
                if getattr(test, "T_star", None) is None:
                    continue
                p2.add_trace(
                    test.strain, test.T_star,
                    label=test.test_id, color=c,
                    linewidth=1.0, alpha=0.85,
                )
            p2.set_xlabel("True Strain")
            p2.set_ylabel("T* (homologous temperature)")
            p2.set_title("Adiabatic Heating Coverage")
            p2.enable_grid()
            p2.refresh()

        # 3. Loading Windows — gray/coloured legend lives in the
        # :class:`ColormapLegend` caption beneath the plot.
        p3 = self._plots.get("loading_windows")
        if p3:
            for test, c in zip(tests, colors):
                strain = test.strain
                stress = test.stress
                n = len(stress)
                # Bound the highlighted slice by w_point, the mask the
                # trainer and fit actually consume — not loading_start /
                # loading_end, which the loader fixes before applying the
                # min-stress / min-strain gates and never updates.  Using
                # the raw bounds drew the window as if the gates were not
                # set.  Falls back to the raw bounds only when no mask is
                # present; with the gates disabled the two coincide.
                w_point = getattr(test, "w_point", None)
                w = np.asarray(w_point) if w_point is not None else np.empty(0)
                in_window = np.flatnonzero(w > 0)
                if in_window.size:
                    i_s = int(in_window[0])
                    i_e = int(in_window[-1])
                else:
                    i_s = max(int(getattr(test, "loading_start", 0)), 0)
                    i_e = min(int(getattr(test, "loading_end", n - 1)), n - 1)

                # Excluded preamble + tail in gray (drawn first so the
                # loading window slice paints on top)
                if i_s > 0:
                    p3.add_trace(
                        strain[: i_s + 1], stress[: i_s + 1],
                        color="lightgrey", linewidth=0.8, alpha=0.6,
                    )
                if i_e < n - 1:
                    p3.add_trace(
                        strain[i_e:], stress[i_e:],
                        color="lightgrey", linewidth=0.8, alpha=0.6,
                    )

                # Loading-window slice in the rate-mapped colour
                p3.add_trace(
                    strain[i_s : i_e + 1], stress[i_s : i_e + 1],
                    label=test.test_id, color=c,
                    linewidth=1.3, alpha=0.9,
                )
            p3.set_xlabel("True Strain")
            p3.set_ylabel("True Stress (MPa)")
            p3.set_title("Loading Windows")
            p3.enable_grid()
            p3.refresh()

    def _clear_display(self) -> None:
        """Reset display when the wizard restarts."""
        if self._manifest_table:
            self._manifest_table.setRowCount(0)
        if self._summary_label:
            self._summary_label.setText("No data loaded")
            self._summary_label.setStyleSheet("color: gray;")
        for plot in self._plots.values():
            if plot:
                plot.clear()

    def validatePage(self) -> bool:
        """Require dataset loaded + at least one included test before advancing."""
        if not self.state.has_dataset():
            self.show_warning("No Data", "Please load experiment data before continuing.")
            return False

        if len(self.state.dataset.tests) == 0:
            self.show_warning(
                "No Tests",
                "No tests passed quality gates. Go back to DQV Setup and "
                "adjust thresholds, then reload.",
            )
            return False

        return True
