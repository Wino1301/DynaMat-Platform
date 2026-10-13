"""
Wizard page 4 — auto-detect pulse windows in the raw signals.

Role
----
Runs :class:`PulseDetector` over the loaded raw signals (incident
bar gauge for incident + reflected pulses, transmitted bar gauge
for transmitted) and records the detected window indices on each
pulse type's ``dyn:PulseDetectionParams`` form-data dict. The user
can override polarity, window length, search bounds, and re-detect.
Elastic tests skip the reflected pulse.

Ontology Terms
--------------
- ``dyn:PulseDetectionParams`` — class targeted by the per-pulse
  forms (incident / transmitted / reflected)
- ``dyn:hasPulsePoints`` / ``dyn:hasStartIndex`` /
  ``dyn:hasEndIndex`` / ``dyn:hasWindowLength`` — outputs of the
  detector, written to the form
- ``dyn:hasWindowSource`` — ``"Computed"``: this page always detects
  the windows it writes
- ``dyn:hasDetectionPolarity`` / ``dyn:hasKTrials`` /
  ``dyn:hasMinSeparation`` — user-tuned detection parameters
- ``dyn:hasSelectionMetric`` — drives metric selection (median /
  peak)
- ``dyn:hasReflectedDetectionParams`` — its ``gui:hasDefaultValue``
  per-link override (``dyn:TensilePolarity``) opens the reflected form
  in tension (:meth:`_apply_pulse_type_defaults`)

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_windows` — supplies
  :class:`PulseDetector`
- :mod:`dynamat.gui.builders.customizable_form_builder` — supplies
  the per-class form builder
- :mod:`dynamat.gui.parsers.rdf_core` — graph helpers for the
  page-level cumulative SHACL validation
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders consumed by the polarity / metric lookup helpers
- :mod:`dynamat.ontology.query.form_defaults` — class and per-link
  ``gui:hasDefaultValue`` defaults

SPARQL Bindings
---------------
Four small lookup helpers (:meth:`_get_polarity_value`,
:meth:`_get_metric_value`, :meth:`_find_polarity_uri`,
:meth:`_find_metric_uri`) route their caller-supplied URI / string
arguments through :mod:`dynamat.ontology.query.binding_helpers`
(``bind_uri`` for URIs, ``bind_literal`` for the polarity / metric
string values).  ``hasPolarityValue`` and ``hasMetricValue`` are
stored as **plain** literals in the catalog (verified via
``g.triples`` inspection), so string bindings use the
default-no-datatype path.
"""

import logging
from typing import Optional, Dict, Tuple, Any
import numpy as np

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTabWidget, QWidget,
)
from PyQt6.QtCore import Qt
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF

from .base_page import BaseSHPBPage
from ...shared.components import SignalSpec, multi_signal_specs
from ......mechanical.shpb.core.pulse_windows import PulseDetector
from ......ontology.query.binding_helpers import (
    bind_literal,
    bind_uri,
    finalize,
)
from .....builders.customizable_form_builder import CustomizableFormBuilder
from .....parsers import rdf_core

logger = logging.getLogger(__name__)

from ..constants import COMPUTED_SOURCE, DYN_NS
from dynamat.ontology.query.form_defaults import class_defaults, link_defaults

_DETECTION_CLASS_URI = f"{DYN_NS}PulseDetectionParams"

# Link from the test to each pulse's detection parameters; the link's
# gui:hasDefaultValue carries that pulse's per-link default overrides.
_DETECTION_LINKS = {
    'incident': f"{DYN_NS}hasIncidentDetectionParams",
    'transmitted': f"{DYN_NS}hasTransmittedDetectionParams",
    'reflected': f"{DYN_NS}hasReflectedDetectionParams",
}


class PulseDetectionPage(BaseSHPBPage):
    # KG-bridge slot declarations. Reads raw data + equipment; writes the
    # three named DetectionParams link properties (reflected only for
    # non-elastic tests — see the conditional shape constraint
    # ReflectedDetectionRequiredConstraint in shpb_compression_shapes.ttl).
    REQUIRES: tuple[str, ...] = (
        "dyn:hasDataSeries",
        "dyn:hasIncidentBar",
    )
    PROVIDES: tuple[str, ...] = (
        "dyn:hasIncidentDetectionParams",
        "dyn:hasTransmittedDetectionParams",
        "dyn:hasReflectedDetectionParams",
    )

    """Pulse detection page for SHPB analysis.

    Features:
    - Configure detection parameters for each pulse type
    - Interactive search bounds adjustment
    - Visualization of detected windows
    - Automatic detection with manual override
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Detect Pulses")
        self.setSubTitle("Configure detection parameters and find pulse windows.")

        self.detectors: Dict[str, PulseDetector] = {}
        self.plot_widget = None

        # Ontology-driven form components
        self.form_builder = CustomizableFormBuilder(ontology_manager)
        self._pulse_forms: Dict[str, QWidget] = {}  # pulse_type -> form widget
        self._form_fields: Dict[str, Dict[str, Any]] = {}  # pulse_type -> {uri -> FormField}

    @property
    def _active_pulse_types(self) -> list:
        """Pulse types for the current test mode."""
        if self.state.is_elastic:
            return ['incident', 'transmitted']
        return ['incident', 'transmitted', 'reflected']

    def _setup_ui(self) -> None:
        """Setup page UI with ontology-driven forms."""
        layout = self._create_base_layout()

        # Create splitter for params and plot
        splitter, params_layout, plot_layout = self._create_splitter_layout(sizes=[400, 600])
        params_layout.setSpacing(6)

        # Tab widget for each pulse type with ontology-generated forms
        self.pulse_tabs = QTabWidget()

        DYN_CLASS = f"{DYN_NS}PulseDetectionParams"
        for pulse_type in self._active_pulse_types:
            form_widget = self.form_builder.build_form(DYN_CLASS, parent=self.pulse_tabs)

            self._pulse_forms[pulse_type] = form_widget
            self._form_fields[pulse_type] = form_widget.form_fields

            self.pulse_tabs.addTab(form_widget, pulse_type.capitalize())

        params_layout.addWidget(self.pulse_tabs)

        # Detection buttons
        btn_layout = QHBoxLayout()

        detect_current_btn = QPushButton("Detect Current")
        detect_current_btn.clicked.connect(self._detect_current_pulse)
        btn_layout.addWidget(detect_current_btn)

        detect_all_btn = QPushButton("Detect All")
        detect_all_btn.clicked.connect(self._detect_all_pulses)
        btn_layout.addWidget(detect_all_btn)

        params_layout.addLayout(btn_layout)

        # Detection results
        results_group, self.result_labels = self._create_pulse_labels(
            "Detection Results", "Not detected"
        )

        params_layout.addWidget(results_group)

        self.plot_widget = self._create_plot(layout=plot_layout)

        layout.addWidget(splitter)
        self._add_status_area()

    def initializePage(self) -> None:
        """Initialize page when it becomes current."""
        super().initializePage()

        # Clear stale visual state from any previous analysis run
        self._clear_display()

        # Restore parameters from state
        self._restore_params()

        # Apply the per-link ontology defaults (the forms open on the class
        # defaults) and the equipment-computed pulse points
        self._apply_pulse_type_defaults()

        # Update plot with raw signals
        self._update_plot()

        # If windows already detected, show them
        if self.state.has_detected_pulses():
            self._update_results_display()
            self._update_plot()

    def _clear_display(self) -> None:
        """Reset result labels and detectors to default state."""
        for pulse_type in self._active_pulse_types:
            self._update_result_label(pulse_type, None)
        self.detectors.clear()

    def validatePage(self) -> bool:
        """Validate before allowing Next."""
        if not self.state.has_detected_pulses():
            self.show_warning(
                "Detection Required",
                "Please detect all pulse windows before continuing."
            )
            return False

        # Save parameters to state
        self._save_params()

        # Record the page's RDF contribution; SHACL validation runs at
        # write-time on the merged final graph (export page).
        page_graph = self._build_page_graph()
        if page_graph is not None:
            self._record_page_graph(page_graph, page_key="pulse_detection")

        return True

    def _build_page_graph(self) -> Optional[Graph]:
        """Build partial RDF graph for SHACL validation of pulse detection data.

        Creates one PulseDetectionParams instance per pulse type using
        InstanceWriter.  Pulse characteristics are now form fields on the
        equipment page and included in its validation graph via cumulative
        merge, so they are not duplicated here.

        Returns:
            RDF graph with PulseDetectionParams instances, or None on error.
        """
        try:
            DYN = Namespace(DYN_NS)
            DETECTION_CLASS = f"{DYN_NS}PulseDetectionParams"
            writer = self._instance_writer
            graph = Graph()
            rdf_core.setup_namespaces(graph, writer.ns_manager)

            # Object properties needing rdf:type on their targets
            range_type_map = {
                "hasDetectionPolarity": DYN.PolarityType,
                "hasSelectionMetric": DYN.DetectionMetric,
                "appliedToSeries": DYN.DataSeries,
            }

            detection_refs = {}
            for pulse_type in self._active_pulse_types:
                form_data = self.state.detection_form_data.get(pulse_type, {})
                if not form_data:
                    continue

                inst_id = f"_val_{pulse_type}_detection"
                instance_ref = writer.create_single_instance(
                    graph, form_data, DETECTION_CLASS, inst_id
                )
                detection_refs[pulse_type] = instance_ref

                # Add rdf:type for object property targets
                for prop_name, range_class in range_type_map.items():
                    uri = f"{DYN_NS}{prop_name}"
                    value = form_data.get(uri)
                    if value and isinstance(value, str):
                        obj_ref = rdf_core.resolve_uri(value, writer.ns_manager)
                        graph.add((obj_ref, RDF.type, range_class))

            return graph

        except Exception as e:
            self.logger.error(f"Failed to build validation graph: {e}")
            return None

    def _apply_pulse_type_defaults(self) -> None:
        """Apply the per-pulse-type defaults on top of the class defaults.

        The detection forms are all ``dyn:PulseDetectionParams``, so the
        form builder opens each on the class defaults
        (``dyn:CompressivePolarity`` for ``dyn:hasDetectionPolarity``).
        The ontology also declares per-link overrides on the link from the
        test to each form's instance (``gui:hasDefaultValue`` on
        ``dyn:hasReflectedDetectionParams``: ``dyn:TensilePolarity``, since
        the reflected wave travels back up the incident bar in tension);
        :func:`~dynamat.ontology.query.form_defaults.link_defaults` reads
        them and this method applies them, the same values the headless
        SHPB service uses.

        It also propagates the equipment-computed ``pulse_points`` into all
        three detection forms.  A per-link override replaces a field only
        while it still holds the class default (not customised by the user
        or loaded from a saved experiment).
        """
        overrides: Dict[str, Dict[str, Any]] = {}

        # --- Per-link ontology overrides (reflected polarity -> tensile) ---
        class_defaults_ = class_defaults(self.ontology_manager, _DETECTION_CLASS_URI)
        for pulse_type in self._active_pulse_types:
            link = _DETECTION_LINKS.get(pulse_type)
            form_widget = self._pulse_forms.get(pulse_type)
            if not link or form_widget is None:
                continue
            link_overrides = link_defaults(self.ontology_manager.graph, link)
            if not link_overrides:
                continue
            current = self.form_builder.get_form_data(form_widget, ignore_visibility=True)
            for prop, value in link_overrides.items():
                if current.get(prop) in (None, "", class_defaults_.get(prop)):
                    overrides.setdefault(pulse_type, {})[prop] = value

        # --- Pulse points from equipment characteristics ---
        chars = self.state.pulse_characteristics
        if chars:
            pulse_points = chars.get('pulse_points')
            if pulse_points is not None:
                pp_uri = f"{DYN_NS}hasPulsePoints"
                for pulse_type in self._active_pulse_types:
                    overrides.setdefault(pulse_type, {})[pp_uri] = int(pulse_points)

        # Apply all overrides
        for pulse_type, data in overrides.items():
            form_widget = self._pulse_forms.get(pulse_type)
            if form_widget and data:
                self.form_builder.set_form_data(form_widget, data)

    def _parse_k_trials(self, k_str: str) -> Tuple[float, ...]:
        """Parse comma-separated k_trials string to tuple."""
        try:
            return tuple(float(k.strip()) for k in k_str.split(','))
        except (ValueError, AttributeError):
            logger.warning(f"Invalid k_trials format: {k_str}, using defaults")
            return (6000.0, 4000.0, 2000.0)

    def _get_polarity_value(self, polarity_uri: Optional[str]) -> str:
        """Get polarity string value from individual URI.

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
            logger.warning(f"Failed to get polarity value: {e}")
            return "compressive"

    def _get_metric_value(self, metric_uri: Optional[str]) -> str:
        """Get metric string value from individual URI.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``metric_uri`` → ``URIRef`` in subject position.
        """
        if not metric_uri:
            return "median"

        try:
            bindings: dict = {}
            subj_ref = bind_uri(bindings, metric_uri)
            query = f"""
            PREFIX dyn: <https://dynamat.utep.edu/ontology#>
            SELECT ?value WHERE {{
                {subj_ref} dyn:hasMetricValue ?value .
            }}
            """
            results = self.ontology_manager.sparql_executor.execute_query(
                query, bindings=finalize(bindings)
            )
            return str(results[0]['value']) if results else "median"
        except Exception as e:
            logger.warning(f"Failed to get metric value: {e}")
            return "median"

    def _find_polarity_uri(self, polarity_str: str) -> Optional[str]:
        """Find PolarityType individual URI by string value.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``polarity_str`` → plain ``Literal`` in
          ``dyn:hasPolarityValue`` object position (catalog storage
          is plain, no datatype).
        """
        try:
            bindings: dict = {}
            val_ref = bind_literal(bindings, polarity_str)
            query = f"""
            PREFIX dyn: <https://dynamat.utep.edu/ontology#>
            SELECT ?individual WHERE {{
                ?individual a dyn:PolarityType ;
                            dyn:hasPolarityValue {val_ref} .
            }}
            """
            results = self.ontology_manager.sparql_executor.execute_query(
                query, bindings=finalize(bindings)
            )
            return str(results[0]['individual']) if results else None
        except Exception as e:
            logger.warning(f"Failed to find polarity URI: {e}")
            return None

    def _find_metric_uri(self, metric_str: str) -> Optional[str]:
        """Find DetectionMetric individual URI by string value.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``metric_str`` → plain ``Literal`` in ``dyn:hasMetricValue``
          object position (catalog storage is plain, no datatype).
        """
        try:
            bindings: dict = {}
            val_ref = bind_literal(bindings, metric_str)
            query = f"""
            PREFIX dyn: <https://dynamat.utep.edu/ontology#>
            SELECT ?individual WHERE {{
                ?individual a dyn:DetectionMetric ;
                            dyn:hasMetricValue {val_ref} .
            }}
            """
            results = self.ontology_manager.sparql_executor.execute_query(
                query, bindings=finalize(bindings)
            )
            return str(results[0]['individual']) if results else None
        except Exception as e:
            logger.warning(f"Failed to find metric URI: {e}")
            return None

    def _restore_params(self) -> None:
        """Restore parameters from state form data to active pulse forms."""
        for pulse_type in self._active_pulse_types:
            form_data = self.state.detection_form_data.get(pulse_type)
            if form_data:
                form_widget = self._pulse_forms[pulse_type]
                self.form_builder.set_form_data(form_widget, form_data)

    def _save_params(self) -> None:
        """Save parameters from all forms to state as form-data dicts.

        Uses ``ignore_visibility=True`` to read all tabs regardless of
        which one is currently active in the QTabWidget.

        Injects computed output properties (window indices) and pulse_points
        into the form data. Reflected detection is applied to the incident
        bar signal (same bar).
        """
        # Get computed pulse_points if available
        computed_pulse_points = None
        if self.state.pulse_characteristics:
            computed_pulse_points = self.state.pulse_characteristics.get('pulse_points')

        for pulse_type in self._active_pulse_types:
            form_widget = self._pulse_forms[pulse_type]
            form_data = self.form_builder.get_form_data(
                form_widget, ignore_visibility=True
            )

            # Inject computed pulse_points from pulse characteristics
            if computed_pulse_points is not None:
                form_data[f"{DYN_NS}hasPulsePoints"] = computed_pulse_points

            # Inject computed window output properties.  The page always
            # detects its windows, so their source is "Computed".
            window = self.state.pulse_windows.get(pulse_type)
            if window:
                form_data[f"{DYN_NS}hasStartIndex"] = window[0]
                form_data[f"{DYN_NS}hasEndIndex"] = window[1]
                form_data[f"{DYN_NS}hasWindowLength"] = window[1] - window[0]
                form_data[f"{DYN_NS}hasWindowSource"] = COMPUTED_SOURCE

            # Inject appliedToSeries link using the URI stored by raw_data_page
            # Reflected detection is applied to the incident bar signal
            series_key = 'incident' if pulse_type == 'reflected' else pulse_type
            series_uri = self.state.raw_series_uris.get(series_key)
            if series_uri:
                form_data[f"{DYN_NS}appliedToSeries"] = series_uri
            else:
                # Fallback: reconstruct URI from test_id (matches raw_data_page logic)
                raw_id = (
                    self.state.test_id
                    or (f"{self.state.specimen_id}_SHPBTest" if self.state.specimen_id else "_val")
                )
                clean_id = raw_id.replace(" ", "_").replace("-", "_")
                form_data[f"{DYN_NS}appliedToSeries"] = f"dyn:{clean_id}_{series_key}"

            self.state.detection_form_data[pulse_type] = form_data

    def _get_current_params(self, pulse_type: str) -> Dict:
        """Extract parameters for PulseDetector from ontology form.

        Args:
            pulse_type: Pulse type

        Returns:
            Parameters dictionary
        """
        form_widget = self._pulse_forms[pulse_type]
        form_data = self.form_builder.get_form_data(
            form_widget, ignore_visibility=True
        )

        # Map ontology properties to PulseDetector kwargs
        params = {
            'pulse_points': form_data.get(f"{DYN_NS}hasPulsePoints", 15000),
            'k_trials': self._parse_k_trials(
                form_data.get(f"{DYN_NS}hasKTrials", "6000,4000,2000")
            ),
            'polarity': self._get_polarity_value(
                form_data.get(f"{DYN_NS}hasDetectionPolarity")
            ),
            'min_separation': form_data.get(f"{DYN_NS}hasMinSeparation"),
        }

        # Detection parameters (passed to find_window)
        params['lower_bound'] = form_data.get(f"{DYN_NS}hasDetectionLowerBound")
        params['upper_bound'] = form_data.get(f"{DYN_NS}hasDetectionUpperBound")
        params['metric'] = self._get_metric_value(
            form_data.get(f"{DYN_NS}hasSelectionMetric")
        )

        return params

    def _detect_current_pulse(self) -> None:
        """Detect pulse for currently selected tab."""
        tab_index = self.pulse_tabs.currentIndex()
        pulse_type = self._active_pulse_types[tab_index]
        try:
            self._detect_pulse(pulse_type)
        except Exception as e:
            self.show_error("Detection Failed", f"{pulse_type}: {e}")

    def _detect_all_pulses(self) -> None:
        """Detect all pulse windows."""
        self.show_progress()
        self.set_status("Detecting pulses...")

        failures = []
        for pulse_type in self._active_pulse_types:
            try:
                self._detect_pulse(pulse_type)
            except Exception as e:
                failures.append(f"{pulse_type}: {e}")

        self.hide_progress()

        if failures:
            self.set_status(f"Detection completed with {len(failures)} failure(s)")
            self.show_error(
                "Detection Issues",
                "Some pulses could not be detected:\n\n" + "\n".join(failures)
            )
        else:
            self.set_status("All pulses detected")

    def _detect_pulse(self, pulse_type: str) -> None:
        """Detect a specific pulse window.

        Args:
            pulse_type: 'incident', 'transmitted', or 'reflected'
        """
        try:
            params = self._get_current_params(pulse_type)

            # Get signal
            if pulse_type == 'reflected':
                # Reflected is on the incident bar signal
                signal = self.state.get_raw_signal('incident')
            else:
                signal = self.state.get_raw_signal(pulse_type)

            if signal is None:
                raise ValueError(f"No signal data for {pulse_type}")

            # Create detector
            detector = PulseDetector(
                pulse_points=params['pulse_points'],
                k_trials=params['k_trials'],
                polarity=params['polarity'],
                min_separation=params['min_separation']
            )

            # Detect window
            window = detector.find_window(
                signal,
                lower_bound=params['lower_bound'],
                upper_bound=params['upper_bound'],
                metric=params['metric'],
                debug=True
            )

            # Store results
            self.state.pulse_windows[pulse_type] = window
            self.detectors[pulse_type] = detector

            # Inject actually-used parameters back into the form so all
            # three detection param instances have the same completeness
            actual_params = {
                f"{DYN_NS}hasPulsePoints": params['pulse_points'],
                f"{DYN_NS}hasKTrials": ','.join(str(k) for k in params['k_trials']),
            }
            if params.get('lower_bound') is not None:
                actual_params[f"{DYN_NS}hasDetectionLowerBound"] = params['lower_bound']
            if params.get('upper_bound') is not None:
                actual_params[f"{DYN_NS}hasDetectionUpperBound"] = params['upper_bound']

            polarity_uri = self._find_polarity_uri(params['polarity'])
            if polarity_uri:
                actual_params[f"{DYN_NS}hasDetectionPolarity"] = polarity_uri
            metric_uri = self._find_metric_uri(params['metric'])
            if metric_uri:
                actual_params[f"{DYN_NS}hasSelectionMetric"] = metric_uri
            if params.get('min_separation') is not None:
                actual_params[f"{DYN_NS}hasMinSeparation"] = params['min_separation']

            self.form_builder.set_form_data(self._pulse_forms[pulse_type], actual_params)

            # Update display
            self._update_result_label(pulse_type, window)
            self._update_plot()

            logger.info(f"Detected {pulse_type} window: {window}")

        except Exception as e:
            self.logger.error(f"Failed to detect {pulse_type}: {e}")
            self._update_result_label(pulse_type, None, str(e))
            raise

    def _update_result_label(
        self,
        pulse_type: str,
        window: Optional[Tuple[int, int]],
        error: str = None
    ) -> None:
        """Update result label for a pulse type."""
        label = self.result_labels.get(pulse_type)
        if not label:
            return

        if error:
            label.setText(f"Error: {error}")
            label.setStyleSheet("color: red;")
        elif window:
            label.setText(f"[{window[0]:,} - {window[1]:,}] ({window[1]-window[0]:,} pts)")
            label.setStyleSheet("color: green;")
        else:
            label.setText("Not detected")
            label.setStyleSheet("color: gray;")

    def _update_results_display(self) -> None:
        """Update all result labels from state."""
        for pulse_type in self._active_pulse_types:
            window = self.state.pulse_windows.get(pulse_type)
            self._update_result_label(pulse_type, window)

    def _update_plot(self) -> None:
        """Update plot with raw signals and detected windows."""
        if not self.plot_widget:
            return

        try:
            time = self.state.get_raw_signal('time')
            incident = self.state.get_raw_signal('incident')
            transmitted = self.state.get_raw_signal('transmitted')

            if time is None:
                self.plot_widget.plot_traces([])
                return

            signals: list[SignalSpec] = []

            # Raw signals (both share the voltage y-axis).
            if incident is not None:
                signals.append(SignalSpec(
                    label='Incident Bar', y=incident, color='blue',
                ))
            if transmitted is not None:
                signals.append(SignalSpec(
                    label='Transmitted Bar', y=transmitted, color='red',
                ))

            # Detected window overlays — per-signal x slices.
            window_colors = {
                'incident': 'cyan',
                'transmitted': 'orange',
                'reflected': 'magenta',
            }
            for pulse_type, window in self.state.pulse_windows.items():
                if not window:
                    continue
                start, end = window
                signal = incident if pulse_type in ('incident', 'reflected') else transmitted
                if signal is None or start >= len(time) or end > len(time):
                    continue
                signals.append(SignalSpec(
                    label=f"{pulse_type.capitalize()} Window",
                    x=time[start:end], y=signal[start:end],
                    color=window_colors.get(pulse_type, 'gray'),
                ))

            self.plot_widget.plot_traces(multi_signal_specs(
                signals, default_x=time, x_series_uri='dyn:Time',
            ))
            self._voltage_ylabel(self.plot_widget)
            self.plot_widget.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update plot: {e}")
