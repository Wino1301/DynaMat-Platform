"""
Wizard page 5 — extract and centre segmented pulses.

Role
----
For each detected pulse window, runs :meth:`PulseDetector.segment_and_center`
to slice and centre a fixed-length pulse segment on the centre of
mass. Produces ``dyn:SegmentationParams`` form data
(``hasSegmentPoints`` + ``hasSegmentThreshold`` +
``hasSegmentSignTolerance``) and stores the resulting numpy arrays
on :attr:`state.segmented_pulses` keyed by pulse type. Centering
shift offsets are tracked separately for diagnostics.

Ontology Terms
--------------
- ``dyn:SegmentationParams`` — class targeted by the form
- ``dyn:hasSegmentPoints`` / ``dyn:hasSegmentThreshold`` /
  ``dyn:hasSegmentSignTolerance`` — user-tuned segmentation
  parameters; the segment length is an operator value pair (the
  ontology default computed, the form's value the operator's when it
  differs; ``state.operator_settings``)

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_windows` — supplies
  :class:`PulseDetector` (used here for the segment + centre
  operation)
- :mod:`dynamat.gui.builders.customizable_form_builder` — supplies
  the per-class form builder
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders consumed by :meth:`_resolve_polarity`

SPARQL Bindings
---------------
:meth:`_resolve_polarity` binds the caller-supplied ``polarity_uri``
as ``URIRef`` via :func:`binding_helpers.bind_uri` and passes the
result to :meth:`SPARQLExecutor.execute_query` as the ``bindings``
keyword (forwarded to :func:`rdflib.plugins.sparql.prepareQuery`
``initBindings``).  Mirrors the pattern in
:meth:`PulseDetectionPage._get_polarity_value`.
"""

import logging
from typing import Any, Optional

import numpy as np

from PyQt6.QtWidgets import QVBoxLayout, QLabel, QPushButton, QWidget
from rdflib import Graph

from .base_page import BaseSHPBPage
from ...shared.components import SignalSpec, multi_signal_specs
from ......mechanical.shpb.core.pulse_windows import PulseDetector
from ......ontology.query.binding_helpers import bind_uri, finalize
from .....builders.customizable_form_builder import CustomizableFormBuilder

logger = logging.getLogger(__name__)

from ..constants import DYN_NS
from dynamat.mechanical.shpb.io import operator_values as OV
from dynamat.mechanical.shpb.io.record_writer import active_pulses, segmentation_graph
from dynamat.mechanical.shpb.pipeline import computed_settings, form_number, note_operator_setting


class SegmentationPage(BaseSHPBPage):
    """Pulse segmentation page for SHPB analysis.

    Features:
    - Configure segment length (n_points)
    - Set noise threshold ratio
    - Visualize centered segments
    """

    # KG-bridge slot declarations. Reads detection results; writes the
    # SegmentationParams sub-instance link.
    REQUIRES: tuple[str, ...] = (
        "dyn:hasIncidentDetectionParams",
        "dyn:hasTransmittedDetectionParams",
    )
    PROVIDES: tuple[str, ...] = (
        "dyn:hasSegmentationParams",
    )

    _state_form_field = 'segmentation_form_data'

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Segment Pulses")
        self.setSubTitle("Extract and center pulse segments from detected windows.")

        self.plot_widget = None

        # Ontology-driven form
        self.form_builder = CustomizableFormBuilder(ontology_manager)
        self._form_widget: Optional[QWidget] = None

    @property
    def _active_pulse_types(self) -> list:
        """Pulse types for the current test mode."""
        if self.state.is_elastic:
            return ['incident', 'transmitted']
        return ['incident', 'transmitted', 'reflected']

    def _setup_ui(self) -> None:
        """Setup page UI with ontology-driven form."""
        layout = self._create_base_layout()

        splitter, params_layout, plot_layout = self._create_splitter_layout()

        # Ontology-driven segmentation parameters form
        SEGMENTATION_CLASS = f"{DYN_NS}SegmentationParams"
        self._form_widget = self.form_builder.build_form(
            SEGMENTATION_CLASS
        )
        params_layout.addWidget(self._form_widget)

        # Info label
        info_label = QLabel(
            "Threshold ratio controls noise suppression.\n"
            "Lower values preserve more signal detail.\n"
            "Typical range: 0.005 - 0.05\n"
            "\n"
            "Sign tolerance admits opposite-sign samples up to that\n"
            "fraction of the peak. 0.0 zeroes all of them; raise it\n"
            "to keep the pulse toe. Typical range: 0.0 - 0.05"
        )
        info_label.setStyleSheet("color: gray; font-size: 10px;")
        params_layout.addWidget(info_label)

        # Segment button
        segment_btn = QPushButton("Segment All Pulses")
        segment_btn.clicked.connect(self._segment_pulses)
        params_layout.addWidget(segment_btn)

        # Results display
        results_group, self.result_labels = self._create_pulse_labels(
            "Segmentation Results", "Not segmented"
        )
        results_layout = results_group.layout()

        # Centering shifts
        results_layout.addWidget(QLabel(""), 3, 0)  # Spacer
        results_layout.addWidget(QLabel("Centering Shifts:"), 4, 0, 1, 2)

        # Every pulse, as the result labels: the UI is built once, and the
        # test mode can change after Back.
        self.shift_labels = {}
        for row, pulse_type in enumerate(self.result_labels, start=5):
            results_layout.addWidget(QLabel(f"  {pulse_type.capitalize()}:"), row, 0)
            label = QLabel("--")
            self.shift_labels[pulse_type] = label
            results_layout.addWidget(label, row, 1)

        params_layout.addWidget(results_group)
        params_layout.addStretch()

        self.plot_widget = self._create_plot(layout=plot_layout)

        layout.addWidget(splitter)
        self._add_status_area()

    def _on_page_ready(self) -> None:
        """Restore saved parameters and results display.

        The form is repopulated first so a re-opened analysis shows
        the parameters the pulses were actually segmented with,
        rather than silently reverting to the ontology defaults.
        """
        self._restore_params()
        if self.state.has_segmented_pulses():
            self._update_results_display()
            self._update_plot()

    def _clear_display(self) -> None:
        """Reset result labels, shift labels, and plot."""
        for label in self.result_labels.values():
            label.setText("Not segmented")
            label.setStyleSheet("color: gray;")
        for label in self.shift_labels.values():
            label.setText("--")
        if self.plot_widget:
            self.plot_widget.clear()
            self.plot_widget.refresh()

    def validatePage(self) -> bool:
        """Validate before allowing Next."""
        if not self.state.has_segmented_pulses():
            self.show_warning(
                "Segmentation Required",
                "Please segment all pulses before continuing."
            )
            return False

        # Save parameters (each setting: the operator's when it differs
        # from the computed one)
        self._save_params()
        computed = computed_settings(self.state, self.ontology_manager, active_pulses(self.state))
        for prop in OV.SEGMENTATION_SETTINGS:
            note_operator_setting(
                self.state, prop, (self.state.segmentation_form_data or {}).get(prop), computed)

        # Record the page's RDF contribution; SHACL validation runs at
        # write-time on the merged final graph (export page).
        page_graph = self._build_page_graph()
        if page_graph is not None:
            self._record_page_graph(page_graph, page_key="segmentation")

        return True

    def _build_page_graph(self) -> Optional[Graph]:
        """Build partial RDF graph for SHACL validation of segmentation data.

        :func:`~dynamat.mechanical.shpb.io.record_writer.segmentation_graph`,
        the headless writer's: the ``dyn:SegmentationParams`` instance with
        its settings as operator value pairs.

        Returns:
            RDF graph with SegmentationParams instance, or None on error.
        """
        if not self.state.segmentation_form_data:
            return None

        try:
            return segmentation_graph(self.state, writer=self._instance_writer,
                                      ontology_manager=self.ontology_manager)
        except Exception as e:
            self.logger.error(f"Failed to build validation graph: {e}")
            return None

    def _settings_form_data(self) -> dict[str, Any]:
        """The form's settings, a 0 threshold or tolerance included.

        The form reads a measurement at 0 as "not filled" and, on a page
        off screen, every field as hidden; both would drop a value, so
        the read ignores visibility and
        :func:`~dynamat.mechanical.shpb.io.operator_values.zeros_kept`
        puts back the zeros.
        """
        return OV.zeros_kept(self.form_builder.get_form_data(self._form_widget, ignore_visibility=True),
                             OV.SEGMENTATION_SETTINGS)

    def _save_params(self) -> None:
        """Save the form's settings to the state."""
        if hasattr(self, '_form_widget'):
            self.state.segmentation_form_data = self._settings_form_data()

    def _get_n_points(self) -> int:
        """Get segment points from form data."""
        points = form_number(self._settings_form_data(), "hasSegmentPoints")
        return int(round(float(points))) if points is not None else 25000

    def _get_thresh_ratio(self) -> float:
        """Get threshold ratio from form data."""
        return float(form_number(self._settings_form_data(), "hasSegmentThreshold") or 0.0)

    def _get_sign_tolerance(self) -> float:
        """Get opposite-sign tolerance from form data (0.0: the strict sign floor)."""
        return float(form_number(self._settings_form_data(), "hasSegmentSignTolerance") or 0.0)

    def _segment_pulses(self) -> None:
        """Segment all detected pulses."""
        self.show_progress()
        self.set_status("Segmenting pulses...")

        try:
            # Get parameters from form
            n_points = self._get_n_points()
            thresh_ratio = self._get_thresh_ratio()
            sign_tolerance = self._get_sign_tolerance()

            # Get raw signals
            incident_signal = self.state.get_raw_signal('incident')
            transmitted_signal = self.state.get_raw_signal('transmitted')

            if incident_signal is None or transmitted_signal is None:
                raise ValueError("Raw signals not available")

            # Segment each pulse
            for pulse_type in self._active_pulse_types:
                window = self.state.pulse_windows.get(pulse_type)
                if not window:
                    raise ValueError(f"No window detected for {pulse_type}")

                # Get appropriate signal (physical wiring: reflected rides on incident bar)
                if pulse_type == 'reflected':
                    signal = incident_signal
                else:
                    signal = incident_signal if pulse_type == 'incident' else transmitted_signal

                # Get detector parameters from detection form data
                detect_form = self.state.detection_form_data.get(pulse_type, {})
                # a unitless measurement since 2026-10-19 (a QV dict in the form data)
                points = form_number(detect_form, "hasPulsePoints")
                pulse_points = int(round(float(points))) if points is not None else 15000
                polarity = self._resolve_polarity(
                    detect_form.get(f"{DYN_NS}hasDetectionPolarity")
                )

                # Create detector for segmentation
                detector = PulseDetector(
                    pulse_points=pulse_points,
                    polarity=polarity
                )

                # Segment and center; the detector reports the centring
                # shift it applied (recomputing it from the centred segment,
                # as this page did until 2026-10-13, always gave ~0).
                result = detector.segment(
                    signal,
                    window,
                    n_points,
                    polarity=polarity,
                    thresh_ratio=thresh_ratio,
                    sign_tolerance=sign_tolerance,
                    debug=True
                )

                # Store results
                self.state.segmented_pulses[pulse_type] = result.data
                self.state.centering_shifts[pulse_type] = result.centering_shift
                self.state.segment_raw_starts[pulse_type] = result.raw_start

                self.logger.info(
                    f"Segmented {pulse_type}: {len(result.data)} points, "
                    f"centring shift={result.centering_shift:+d}"
                )

            # Save form data with computed values
            self._save_params()

            # Update display
            self._update_results_display()
            self._update_plot()

            self.set_status("All pulses segmented successfully")

        except Exception as e:
            self.logger.error(f"Segmentation failed: {e}")
            self.set_status(f"Error: {e}", is_error=True)
            self.show_error("Segmentation Failed", str(e))

        finally:
            self.hide_progress()

    def _update_results_display(self) -> None:
        """Update results labels."""
        for pulse_type in self._active_pulse_types:
            segment = self.state.segmented_pulses.get(pulse_type)
            shift = self.state.centering_shifts.get(pulse_type)

            if segment is not None:
                # Calculate some stats
                peak = np.max(np.abs(segment))
                nonzero = np.count_nonzero(segment)

                self.result_labels[pulse_type].setText(
                    f"{len(segment):,} pts, peak={peak:.4e}, nonzero={nonzero:,}"
                )
                self.result_labels[pulse_type].setStyleSheet("color: green;")

                if shift is not None:
                    self.shift_labels[pulse_type].setText(f"{shift:+d} pts")
            else:
                self.result_labels[pulse_type].setText("Not segmented")
                self.result_labels[pulse_type].setStyleSheet("color: gray;")
                self.shift_labels[pulse_type].setText("--")

    def _resolve_polarity(self, polarity_uri: Optional[str]) -> str:
        """Resolve a PolarityType individual URI to its string value.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``polarity_uri`` → ``URIRef`` in subject position.
        """
        if not polarity_uri:
            return "compressive"
        try:
            bindings: dict = {}
            subj_ref = bind_uri(bindings, polarity_uri)
            query = f"""
            PREFIX dyn: <https://dynamat.utep.edu/ontology#>
            SELECT ?value WHERE {{
                {subj_ref} dyn:hasPolarityValue ?value .
            }}
            """
            results = self.ontology_manager.sparql_executor.execute_query(
                query, bindings=finalize(bindings)
            )
            return str(results[0]['value']) if results else "compressive"
        except Exception as e:
            logger.warning(f"Failed to resolve polarity URI: {e}")
            return "compressive"

    def _update_plot(self) -> None:
        """Update plot with segmented pulses."""
        if not self.plot_widget:
            return

        try:
            n_points = self._get_n_points()

            # Create time vector for segment preview (μs)
            dt_us = self.state.sampling_interval or 1.0
            time = np.arange(n_points) * dt_us

            colors = {
                'incident': 'blue',
                'transmitted': 'red',
                'reflected': 'green',
            }

            signals = [
                SignalSpec(
                    label=pulse_type.capitalize(), y=segment,
                    color=colors.get(pulse_type, 'gray'),
                )
                for pulse_type, segment in self.state.segmented_pulses.items()
                if segment is not None
            ]

            self.plot_widget.plot_traces(multi_signal_specs(
                signals, default_x=time, x_series_uri='dyn:Time',
            ))
            self._voltage_ylabel(self.plot_widget)
            self.plot_widget.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update plot: {e}")
