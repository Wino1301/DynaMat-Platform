"""
Wizard page 6 — multi-criterion pulse alignment for equilibrium.

Role
----
Runs :class:`PulseAligner` to find the reflected / transmitted
shift values: a weighted fitness decided by the toe and equilibrium-timing
terms, with FBC (force balance), CCC (concordance correlation), SRCV
(strain rate coefficient of variation) and NRMSE (normalised RMSE) as
tie-breaks — the weights live on the ``dyn:AlignmentParams`` form; the
gauges' volts-to-strain factors put the pulses in strain for the
timing terms. Outputs the
aligned pulse arrays to :attr:`state.aligned_pulses` and the time
vector to :attr:`state.time_vector`.

Ontology Terms
--------------
- ``dyn:AlignmentParams`` — class targeted by the form
- ``dyn:hasToeWeight`` / ``dyn:hasTimingWeight`` — the deciding
  fitness terms (T's toe on the incident's; the crossing times of
  T + R against the incident); ``dyn:hasFBCWeight`` /
  ``dyn:hasCCCWeight`` / ``dyn:hasSRCVWeight`` / ``dyn:hasNRMSEWeight``
  — the equilibrium tie-breaks; ``dyn:hasRampMatchWeight`` /
  ``dyn:hasInitialLinearityWeight`` — the operator's criterion as shape,
  0 (off) by default.  Read by
  :func:`dynamat.mechanical.shpb.pipeline.alignment_weights`
- ``dyn:hasReflectedShiftValue`` / ``dyn:hasTransmittedShiftValue``
  — alignment outputs (sample-index shifts)
- ``dyn:hasFrontThreshold`` — user-tuned fraction of peak
  |incident| that defines t=0; read from the form by
  :meth:`_get_front_threshold`
- ``dyn:hasFrontIndex`` — the resulting t=0 sample index
  (read-only output)
- ``dyn:hasAlignmentSeed`` — seed passed to the search and stored, so
  a re-run on the same pulses and bounds repeats the shifts
- ``dyn:hasShiftSource`` — ``"User"`` when both search bounds of every
  shift are pinned (min = max: the operator set the shifts by hand),
  else ``"Computed"``

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` — supplies
  :class:`PulseAligner`
- :mod:`dynamat.ontology.query` — supplies
  :func:`extract_numeric_value` for QV-aware specimen / equipment
  property reads
"""

import io
import logging
from contextlib import redirect_stdout
from typing import Optional, Dict

import numpy as np

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QGridLayout, QTabWidget, QWidget,
    QPlainTextEdit,
)

from PyQt6.QtGui import QFont
from rdflib import Graph

from .base_page import BaseSHPBPage
from ...shared.components import SignalSpec, multi_signal_specs
from ......mechanical.shpb.core.pulse_alignment import (
    PulseAligner,
    DEFAULT_FRONT_THRESHOLD,
)
from ......mechanical.shpb.pipeline import alignment_weights, shift_source, strain_factors
from ......ontology.query import extract_numeric_value
from .....builders.customizable_form_builder import CustomizableFormBuilder

logger = logging.getLogger(__name__)

from ..constants import DYN_NS
from dynamat.ontology.query.form_defaults import class_defaults


class _TextWidgetLogHandler(logging.Handler):
    """Logging handler that appends records to a QPlainTextEdit widget."""

    def __init__(self, widget: QPlainTextEdit) -> None:
        super().__init__()
        self._widget = widget
        self.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._widget.appendPlainText(self.format(record))
        except Exception:
            self.handleError(record)


class AlignmentPage(BaseSHPBPage):
    # KG-bridge slot declarations. Reads segmentation output + bar
    # properties (wave speed, length); writes the AlignmentParams sub-
    # instance link plus the resulting shift values on the test instance.
    REQUIRES: tuple[str, ...] = (
        "dyn:hasSegmentationParams",
        "dyn:hasIncidentBar",
        "dyn:hasTransmissionBar",
    )
    PROVIDES: tuple[str, ...] = (
        "dyn:hasAlignmentParams",
    )

    """Pulse alignment page for SHPB analysis.

    Features:
    - Configure alignment weights
    - Set k_linear parameter
    - Define search bounds for shifts
    - Visualize aligned pulses and equilibrium
    """

    _state_form_field = 'alignment_form_data'

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Align Pulses")
        self.setSubTitle("Optimize pulse alignment for stress equilibrium.")

        self.aligner: Optional[PulseAligner] = None
        self.plot_tabs: Optional[QTabWidget] = None
        self.log_display: Optional[QPlainTextEdit] = None

        # Ontology-driven form
        self.form_builder = CustomizableFormBuilder(ontology_manager)
        self._form_widget: Optional[QWidget] = None

    def _setup_ui(self) -> None:
        """Setup page UI with ontology-driven form."""
        layout = self._create_base_layout()

        # Create splitter with left params / right plot panels
        splitter, params_layout, plot_layout = self._create_splitter_layout()

        # Left: Parameters (ontology-driven form)
        ALIGNMENT_CLASS = f"{DYN_NS}AlignmentParams"
        self._form_widget = self.form_builder.build_form(
            ALIGNMENT_CLASS, parent=None
        )
        params_layout.addWidget(self._form_widget)

        # "Linear Region" display label (not persisted, display-only)
        self.linear_label = QLabel("Linear Region: --")
        self.linear_label.setStyleSheet("color: gray; font-size: 10px;")
        params_layout.addWidget(self.linear_label)

        # Align button
        align_btn = QPushButton("Run Alignment")
        align_btn.clicked.connect(self._run_alignment)
        params_layout.addWidget(align_btn)

        # Log / results display — fills remaining left-panel space
        self.log_display = QPlainTextEdit()
        self.log_display.setReadOnly(True)
        self.log_display.setPlaceholderText(
            "Alignment log and results will appear here after running alignment."
        )
        log_font = QFont("Courier New", 8)
        self.log_display.setFont(log_font)
        self.log_display.setMinimumHeight(80)
        params_layout.addWidget(self.log_display, 1)  # stretch=1

        # Right: Plots
        self.plot_tabs = QTabWidget()

        # Aligned pulses plot
        self.aligned_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Aligned Pulses"
        )

        # Equilibrium plot
        self.equilibrium_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Equilibrium Check"
        )

        plot_layout.addWidget(self.plot_tabs)

        layout.addWidget(splitter)
        self._add_status_area()

    def _on_page_ready(self) -> None:
        # Repopulate the form first so a re-opened analysis shows the
        # parameters the alignment actually ran with — most importantly
        # hasFrontThreshold, which is now an input and would otherwise
        # silently revert to the ontology default.
        self._restore_params()
        if self.state.has_aligned_pulses():
            self._update_results_display()
            self._restore_log_display()
            self._update_plots()

    def _clear_display(self) -> None:
        """Reset linear label, log display, and plots."""
        self.linear_label.setText("Linear Region: --")
        if self.log_display is not None:
            self.log_display.clear()
        if self.aligned_plot:
            self.aligned_plot.clear()
            self.aligned_plot.refresh()
        if self.equilibrium_plot:
            self.equilibrium_plot.clear()
            self.equilibrium_plot.refresh()

    def validatePage(self) -> bool:
        """Validate before allowing Next."""
        if not self.state.has_aligned_pulses():
            self.show_warning(
                "Alignment Required",
                "Please run alignment before continuing."
            )
            return False

        # Save parameters
        self._save_params()

        # Record the page's RDF contribution; SHACL validation runs at
        # write-time on the merged final graph (export page).
        page_graph = self._build_page_graph()
        if page_graph is not None:
            self._record_page_graph(page_graph, page_key="alignment")

        return True

    def _build_page_graph(self) -> Optional[Graph]:
        """Build partial RDF graph for SHACL validation of alignment data.

        Returns:
            RDF graph with AlignmentParams instance, or None on error.
        """
        if not self.state.alignment_form_data:
            return None

        try:
            return self._build_graph_from_form_data(
                self.state.alignment_form_data,
                f"{DYN_NS}AlignmentParams",
                "_val_alignment",
            )
        except Exception as e:
            self.logger.error(f"Failed to build validation graph: {e}")
            return None

    def _save_params(self) -> None:
        """Save parameters from ontology form to state as form-data dict.

        Merges widget values with previously injected computed values
        (e.g. shift values from alignment) that the form may not capture.
        """
        form_data = self.form_builder.get_form_data(self._form_widget)
        # Preserve computed values already in state that the form may not capture
        if self.state.alignment_form_data:
            for key, value in self.state.alignment_form_data.items():
                if key not in form_data and value is not None:
                    form_data[key] = value
        self.state.alignment_form_data = form_data

    def _append_log(self, message: str) -> None:
        """Append a line to the log display."""
        if self.log_display is not None:
            self.log_display.appendPlainText(message)

    def _restore_log_display(self) -> None:
        """Repopulate log display from saved state when re-entering the page."""
        if not self.state.alignment_form_data or self.log_display is None:
            return

        d = self.state.alignment_form_data
        shift_t = d.get(f"{DYN_NS}hasTransmittedShiftValue")
        shift_r = d.get(f"{DYN_NS}hasReflectedShiftValue")
        front_idx = d.get(f"{DYN_NS}hasFrontIndex")
        k_linear = d.get(f"{DYN_NS}hasKLinear", 0.35)

        if shift_t is None or shift_r is None:
            return

        lines = ["=== Previous Alignment Results ===",
                 f"Transmitted shift: {int(shift_t):+d} samples",
                 f"Reflected shift:   {int(shift_r):+d} samples"]

        incident = (self.state.aligned_pulses or {}).get('incident')
        if front_idx is not None and incident is not None:
            start, end = PulseAligner.scoring_region(incident, float(k_linear))
            lines += [f"Front index:       {int(front_idx)}",
                      f"Scoring region:    [{start}, {end}] ({end - start} samples)"]

        self.log_display.setPlainText("\n".join(lines))

    def _get_front_threshold(self, form_data: Dict) -> float:
        """Read the t=0 front threshold from form data.

        Absent (a TTL written while the field was read-only, or a
        cleared widget) falls back to
        :data:`~dynamat.mechanical.shpb.core.pulse_alignment.DEFAULT_FRONT_THRESHOLD`,
        which is the value such tests were actually processed with.

        Parameters
        ----------
        form_data : dict
            Property-URI keyed form data for ``dyn:AlignmentParams``.

        Returns
        -------
        float
            Fraction of peak |incident| that defines t=0.
        """
        value = form_data.get(f"{DYN_NS}hasFrontThreshold")
        return DEFAULT_FRONT_THRESHOLD if value is None else float(value)

    @staticmethod
    def _shift_source(search_bounds_t, search_bounds_r, is_elastic: bool) -> str:
        """``"User"`` when every shift's bounds are pinned (min = max), else ``"Computed"``.

        Pinned bounds are how an operator sets a shift by hand on this
        page: the search then has one candidate.  The elastic test has no
        reflected shift, so only the transmitted bounds count.  The rule
        is :func:`dynamat.mechanical.shpb.pipeline.shift_source`, which the
        headless SHPB service applies too.
        """
        return shift_source(tuple(search_bounds_t), tuple(search_bounds_r), is_elastic)

    def _default_seed(self) -> int:
        """The ontology's default search seed (``gui:hasDefaultValue`` on ``dyn:hasAlignmentSeed``)."""
        defaults = class_defaults(self.ontology_manager, f"{DYN_NS}AlignmentParams")
        return int(defaults.get(f"{DYN_NS}hasAlignmentSeed", 1))

    def _run_alignment(self) -> None:
        """Run pulse alignment optimization."""
        self.show_progress()
        self.set_status("Running alignment optimization...")

        if self.log_display is not None:
            self.log_display.clear()
        self._append_log("Starting pulse alignment optimization...")

        try:
            # Get parameters from form
            form_data = self.form_builder.get_form_data(self._form_widget)

            k_linear = form_data.get(f"{DYN_NS}hasKLinear", 0.35)
            front_thresh = self._get_front_threshold(form_data)
            # The eight fitness weights (absent: the pre-2026-10-15 value).
            weights = alignment_weights(form_data)
            search_bounds_t = (
                form_data.get(f"{DYN_NS}hasTransmittedSearchMin", -100),
                form_data.get(f"{DYN_NS}hasTransmittedSearchMax", 100),
            )
            search_bounds_r = (
                form_data.get(f"{DYN_NS}hasReflectedSearchMin", -100),
                form_data.get(f"{DYN_NS}hasReflectedSearchMax", 100),
            )
            # Read-only field opened on its ontology default
            # (gui:hasDefaultValue on dyn:hasAlignmentSeed); stored with
            # the shifts so the search can be repeated exactly.
            seed = int(form_data.get(f"{DYN_NS}hasAlignmentSeed") or self._default_seed())

            self._append_log(f"\n=== Parameters ===")
            self._append_log(f"k_linear:      {k_linear}")
            self._append_log(f"front_thresh:  {front_thresh}")
            self._append_log(
                f"Weights:       fbc={weights['fbc']:.2f}  ccc={weights['ccc']:.2f}"
                f"  srcv={weights['srcv']:.2f}  nrmse={weights['nrmse']:.2f}"
            )
            self._append_log(
                f"Timing:        toe={weights['toe']:.3f}  timing={weights['timing']:.3f}"
            )
            if weights['ramp'] or weights['linearity']:
                self._append_log(
                    f"Criterion:     ramp={weights['ramp']:.2f}  "
                    f"linearity={weights['linearity']:.2f}"
                )
            self._append_log(
                f"Bounds T:      [{search_bounds_t[0]}, {search_bounds_t[1]}]"
            )
            self._append_log(
                f"Bounds R:      [{search_bounds_r[0]}, {search_bounds_r[1]}]"
            )
            self._append_log(f"Seed:          {seed}")

            # Get equipment properties
            equipment = self.state.equipment_properties
            if not equipment:
                raise ValueError("Equipment properties not available")

            # Get bar wave speed and specimen height
            bar_wave_speed = extract_numeric_value(
                equipment.get('incident_bar', {}).get('wave_speed')
            )
            if not bar_wave_speed:
                raise ValueError("Bar wave speed not available")

            # Get segmented pulses
            incident = self.state.segmented_pulses.get('incident')
            transmitted = self.state.segmented_pulses.get('transmitted')

            if incident is None or transmitted is None:
                raise ValueError("Segmented pulses not available")

            # Create time vector in ms (PulseAligner convention: mm/ms, mm, ms)
            dt_ms = (self.state.sampling_interval or 1.0) * 1e-3  # μs → ms
            time_vector = np.arange(len(incident)) * dt_ms

            # Attach a temporary log handler and capture scipy's disp output
            log_handler = _TextWidgetLogHandler(self.log_display)
            log_handler.setLevel(logging.DEBUG)
            aligner_logger = logging.getLogger(
                'dynamat.mechanical.shpb.core.pulse_alignment'
            )
            aligner_logger.addHandler(log_handler)

            self._append_log("\n=== Optimization ===")
            stdout_buf = io.StringIO()

            if self.state.is_elastic:
                # --- Elastic 2-pulse alignment ---
                self.aligner = PulseAligner(
                    bar_wave_speed=bar_wave_speed,
                    specimen_height=1.0,  # Placeholder (not used in elastic alignment)
                    k_linear=k_linear,
                    weights=weights,
                    strain_factors=strain_factors(equipment),
                )
                try:
                    with redirect_stdout(stdout_buf):
                        aligned_inc, aligned_trs, shift_t = (
                            self.aligner.align_elastic(
                                incident,
                                transmitted,
                                time_vector,
                                search_bounds_t=search_bounds_t,
                                debug=True,
                                seed=seed,
                            )
                        )
                finally:
                    aligner_logger.removeHandler(log_handler)

                shift_r = 0  # No reflected shift

                self.state.aligned_pulses = {
                    'incident': aligned_inc,
                    'transmitted': aligned_trs,
                }
            else:
                # --- Standard 3-pulse alignment ---
                reflected = self.state.segmented_pulses.get('reflected')
                if reflected is None:
                    raise ValueError("Reflected segmented pulse not available")

                specimen_data = self.state.specimen_data or {}
                specimen_height = extract_numeric_value(
                    specimen_data.get(f'{DYN_NS}hasOriginalHeight')
                )
                if not specimen_height:
                    raise ValueError("Specimen height not available")

                self.aligner = PulseAligner(
                    bar_wave_speed=bar_wave_speed,
                    specimen_height=float(specimen_height),
                    k_linear=k_linear,
                    weights=weights,
                    front_threshold=front_thresh,
                    strain_factors=strain_factors(equipment),
                )
                try:
                    with redirect_stdout(stdout_buf):
                        aligned_inc, aligned_trans, aligned_ref, shift_t, shift_r = (
                            self.aligner.align(
                                incident,
                                transmitted,
                                reflected,
                                time_vector,
                                search_bounds_t=search_bounds_t,
                                search_bounds_r=search_bounds_r,
                                debug=True,
                                seed=seed,
                            )
                        )
                finally:
                    aligner_logger.removeHandler(log_handler)

                self.state.aligned_pulses = {
                    'incident': aligned_inc,
                    'transmitted': aligned_trans,
                    'reflected': aligned_ref
                }

            # Flush any scipy disp lines (differential_evolution uses print())
            scipy_out = stdout_buf.getvalue().strip()
            if scipy_out:
                for line in scipy_out.splitlines():
                    self._append_log(line)

            # Compute aligned time axis (t=0 at incident pulse rise)
            aligned_inc_arr = self.state.aligned_pulses['incident']
            time_aligned, front_idx = PulseAligner.compute_aligned_time(
                aligned_inc_arr, dt_ms, front_thresh=front_thresh
            )
            self.state.time_vector = time_aligned

            # The region the aligner actually scored (the incident is never
            # shifted, so the segmented and aligned frames agree).  Until
            # 2026-10-13 this showed front_idx + k_linear * len, a range
            # the fitness never saw.
            region_start, region_end = PulseAligner.scoring_region(aligned_inc_arr, k_linear)

            # Save form data with injected computed values.  hasFrontThreshold
            # is no longer injected here — it is a user input now, so
            # get_form_data already carries the value the run used.
            form_data = self.form_builder.get_form_data(self._form_widget)
            form_data[f"{DYN_NS}hasTransmittedShiftValue"] = shift_t
            form_data[f"{DYN_NS}hasReflectedShiftValue"] = shift_r
            form_data[f"{DYN_NS}hasFrontIndex"] = front_idx
            form_data[f"{DYN_NS}hasCenteredSegmentPoints"] = self.state.get_segmentation_param('hasSegmentPoints')
            form_data[f"{DYN_NS}hasAlignmentSeed"] = seed
            form_data[f"{DYN_NS}hasShiftSource"] = self._shift_source(
                search_bounds_t, search_bounds_r, self.state.is_elastic,
            )
            self.state.alignment_form_data = form_data

            # Update read-only fields in form display
            result_data = {
                f"{DYN_NS}hasTransmittedShiftValue": shift_t,
                f"{DYN_NS}hasFrontIndex": front_idx,
            }
            if not self.state.is_elastic:
                result_data[f"{DYN_NS}hasReflectedShiftValue"] = shift_r
            self.form_builder.set_form_data(self._form_widget, result_data)

            # Show results summary in log
            self._append_log("\n=== Results ===")
            self._append_log(f"Transmitted shift: {shift_t:+d} samples")
            if not self.state.is_elastic:
                self._append_log(f"Reflected shift:   {shift_r:+d} samples")
            self._append_log(f"Front index:       {front_idx}")
            self._append_log(
                f"Scoring region:    [{region_start}, {region_end}] "
                f"({region_end - region_start} samples)"
            )

            # Update display
            self._update_results_display()
            self._update_plots()

            self.set_status("Alignment completed successfully")
            self.logger.info(f"Alignment: shift_t={shift_t}, shift_r={shift_r}")

        except Exception as e:
            self.logger.error(f"Alignment failed: {e}")
            self._append_log(f"\nERROR: {e}")
            self.set_status(f"Error: {e}", is_error=True)
            self.show_error("Alignment Failed", str(e))

        finally:
            self.hide_progress()

    def _update_results_display(self) -> None:
        """Update the display-only label with the region the aligner scores."""
        k_linear = self.state.get_alignment_param('hasKLinear')
        if k_linear is not None:
            incident = self.state.aligned_pulses.get('incident')
            if incident is not None:
                start, end = PulseAligner.scoring_region(incident, float(k_linear))
                self.linear_label.setText(
                    f"Linear Region: [{start}, {end}] ({end - start} samples)"
                )
                return
        self.linear_label.setText("Linear Region: --")

    def _update_plots(self) -> None:
        """Update plots with aligned pulses."""
        self._update_aligned_plot()
        self._update_equilibrium_plot()

    def _update_aligned_plot(self) -> None:
        """Update aligned pulses plot."""
        if not self.aligned_plot:
            return

        try:
            time = self.state.time_vector
            if time is None:
                self.aligned_plot.plot_traces([])
                return

            colors = {
                'incident': 'blue',
                'transmitted': 'red',
                'reflected': 'green',
            }
            signals = [
                SignalSpec(
                    label=pulse_type.capitalize(), y=signal,
                    color=colors.get(pulse_type, 'gray'),
                )
                for pulse_type, signal in self.state.aligned_pulses.items()
                if signal is not None
            ]

            self.aligned_plot.plot_traces(multi_signal_specs(
                signals, default_x=time, x_series_uri='dyn:Time',
            ))
            self._voltage_ylabel(self.aligned_plot)
            # Reference line at t = 0 (added after plot_traces; the
            # latter doesn't manage reference lines).
            self.aligned_plot.add_reference_line(
                orientation='v', value=0.0,
                color='k', linestyle='--', linewidth=1, alpha=0.5,
            )
            self.aligned_plot.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update aligned plot: {e}")

    def _update_equilibrium_plot(self) -> None:
        """Update equilibrium check plot."""
        if not self.equilibrium_plot:
            return

        try:
            incident = self.state.aligned_pulses.get('incident')
            transmitted = self.state.aligned_pulses.get('transmitted')
            reflected = self.state.aligned_pulses.get('reflected')
            time = self.state.time_vector

            if incident is None or transmitted is None or reflected is None:
                self.equilibrium_plot.plot_traces([])
                return

            t_minus_r = transmitted - reflected

            signals = [
                SignalSpec(label='Incident', y=incident, color='blue'),
                SignalSpec(label='Transmitted \u2212 Reflected', y=t_minus_r, color='red'),
            ]

            self.equilibrium_plot.plot_traces(multi_signal_specs(
                signals, default_x=time, x_series_uri='dyn:Time',
            ))
            self._voltage_ylabel(self.equilibrium_plot)
            self.equilibrium_plot.add_reference_line(
                orientation='v', value=0.0,
                color='k', linestyle='--', linewidth=1, alpha=0.5,
            )
            self.equilibrium_plot.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update equilibrium plot: {e}")
