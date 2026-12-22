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
- ``dyn:hasPulsePoints`` — the count the detector looks for: an
  operator value pair (the striker's 2L/C computed, the form's value the
  operator's when it differs; ``state.operator_settings``)
- ``dyn:hasKTrials`` — an operator value pair too (the ontology default
  computed, per pulse; a typed list is the operator's when it differs)
- ``dyn:hasPulseWindow`` (``dyn:PulseWindow``: ``dyn:hasStartIndex`` /
  ``dyn:hasEndIndex`` / ``dyn:hasWindowLength``) — the detector's
  window (``state.computed_windows``, ``dc:source "Computed"``) and a
  loaded record's operator window (``state.user_windows``, ``"User"``),
  kept in effect until the operator re-detects that pulse
- ``dyn:hasDetectionPolarity`` / ``dyn:hasKTrials`` /
  ``dyn:hasMinSeparation`` — user-tuned detection parameters, the
  k-trials and the separation operator value pairs like the bounds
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
- :mod:`dynamat.mechanical.shpb.io.record_writer` — builds the page
  graph (:func:`detection_graph`)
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
from rdflib import Graph

from .base_page import BaseSHPBPage
from ...shared.components import SignalSpec, multi_signal_specs
from ......mechanical.shpb.core.pulse_windows import PulseDetector
from ......ontology.query.binding_helpers import (
    bind_literal,
    bind_uri,
    finalize,
)
from .....builders.customizable_form_builder import CustomizableFormBuilder

logger = logging.getLogger(__name__)

from ..constants import DYN_NS
from dynamat.ontology.query.form_defaults import class_defaults, link_defaults
from dynamat.mechanical.shpb.io.record_writer import detection_graph
from dynamat.mechanical.shpb.io import operator_values as OV
from dynamat.mechanical.shpb.pipeline import (
    check_windows,
    as_int,
    computed_settings,
    derived_pulse_points,
    detect_windows,
    form_number,
    note_operator_setting,
    settle_windows,
)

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
        # The loaded record whose computed windows this page recomputed (once per load).
        self._recomputed_for: Any = None

    @property
    def _active_pulse_types(self) -> list:
        """Pulse types for the current test mode."""
        if self.state.is_elastic:
            return ['incident', 'transmitted']
        return list(_DETECTION_LINKS)

    def _setup_ui(self) -> None:
        """Setup page UI with ontology-driven forms."""
        layout = self._create_base_layout()

        # Create splitter for params and plot
        splitter, params_layout, plot_layout = self._create_splitter_layout(sizes=[400, 600])
        params_layout.setSpacing(6)

        # Tab widget for each pulse type with ontology-generated forms.  All
        # three are built whatever the test mode: the UI is built once, and
        # the mode can change after Back (_configure_for_test_mode).
        self.pulse_tabs = QTabWidget()

        DYN_CLASS = f"{DYN_NS}PulseDetectionParams"
        for pulse_type in _DETECTION_LINKS:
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

        self._configure_for_test_mode()

        # Clear stale visual state from any previous analysis run
        self._clear_display()

        # Restore parameters from state
        self._restore_params()

        # Apply the per-link ontology defaults (the forms open on the class
        # defaults) and the equipment-computed pulse points
        self._apply_pulse_type_defaults()

        # A loaded record: the computed windows recomputed, its operator
        # windows kept in effect
        self._restore_windows()

        # Update plot with raw signals
        self._update_plot()

        # If windows already detected, show them
        if self.state.has_detected_pulses():
            self._update_results_display()
            self._update_plot()

    def _configure_for_test_mode(self) -> None:
        """Show the tabs of the current test mode's pulses (no reflected one on an elastic test)."""
        for index, pulse_type in enumerate(_DETECTION_LINKS):
            self.pulse_tabs.setTabVisible(index, pulse_type in self._active_pulse_types)

    def _clear_display(self) -> None:
        """Reset result labels and detectors to default state."""
        for pulse_type in _DETECTION_LINKS:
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

        :func:`~dynamat.mechanical.shpb.io.record_writer.detection_graph`:
        one ``dyn:PulseDetectionParams`` per active pulse (placeholder
        ``dyn:_val_<pulse>_detection``), with ``rdf:type`` on the polarity,
        metric and series targets.

        Returns:
            RDF graph with PulseDetectionParams instances, or None on error.
        """
        try:
            return detection_graph(self.state, writer=self._instance_writer)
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

        It also fills ``dyn:hasPulsePoints`` with the equipment-computed
        ``pulse_points`` (the striker's ``2L/C``, the computed value)
        unless the operator set a count for the pulse
        (``state.operator_settings``: a loaded record's operator value, or
        one this page saved on an earlier visit), as the headless service
        keeps a stored operator value on a re-analysis
        (:func:`~dynamat.mechanical.shpb.pipeline.derived_pulse_points`
        is the shared pulse-points rule); a stored computed count is
        recomputed.  A changed striker is a newer choice: the equipment
        page then drops the operator's pulse points
        (:meth:`EquipmentPage._store_pulse_characteristics`), and the
        derived value applies.  A per-link override replaces a field only
        while the form still holds the class default and
        ``state.detection_form_data`` carries none.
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
            chosen = self.state.detection_form_data.get(pulse_type) or {}
            current = self.form_builder.get_form_data(form_widget, ignore_visibility=True)
            for prop, value in link_overrides.items():
                if prop not in chosen and current.get(prop) in (None, "", class_defaults_.get(prop)):
                    overrides.setdefault(pulse_type, {})[prop] = value

        # --- Pulse points from equipment characteristics, where none was chosen ---
        for pulse_type in self._active_pulse_types:
            chosen = ({OV.PULSE_POINTS}
                      if OV.slot(OV.PULSE_POINTS, pulse_type) in self.state.operator_settings else set())
            points = derived_pulse_points(self.state.pulse_characteristics, chosen)
            if points is not None:
                overrides.setdefault(pulse_type, {})[f"{DYN_NS}hasPulsePoints"] = points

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

    def _restore_windows(self) -> None:
        """A loaded record: recompute the computed windows, keep the operator's in effect.

        The re-analysis rule both routes share (2026-10-19): the computed
        windows are recomputed with the shared detector
        (:func:`~dynamat.mechanical.shpb.pipeline.detect_windows`, the
        parameters on the forms: the record's detection, the operator's
        pulse points, else the striker's 2L/C), and a stored operator
        window (``state.user_windows``, from
        :class:`~dynamat.mechanical.shpb.io.TestTTLLoader`; the headless
        ``--windows``, or a legacy record's unsourced window) stays in
        effect once :func:`~dynamat.mechanical.shpb.pipeline.check_windows`
        finds it inside the raw signal
        (:func:`~dynamat.mechanical.shpb.pipeline.settle_windows`).  Runs
        once per loaded record; "Detect Current" / "Detect All" then
        replace a pulse's window with a detected one (the operator accepts
        the method's window: its operator window is dropped).  Until
        2026-10-16 every stored window was dropped (A356-0024 re-saved with
        ``--windows`` +200 re-opened detected: T 2589 -> 2584); until
        2026-10-19 the stored computed windows were re-detected only on a
        click.
        """
        loaded = self.state.loaded_test_ttl
        if not self.state._loaded_from_previous or loaded is None or self._recomputed_for == loaded:
            return
        self._recomputed_for = loaded
        pulses = self._active_pulse_types
        n_samples = len(self.state.raw_df) if self.state.raw_df is not None else 0
        kept = {}
        for pulse, window in self.state.user_windows.items():
            if pulse not in pulses:
                continue
            try:
                kept.update(check_windows({pulse: window}, [pulse], n_samples))
            except ValueError as e:
                self.logger.warning(f"Operator window not kept: {e}")
        self.state.user_windows = kept
        self._read_forms()
        try:
            self.state.computed_windows = detect_windows(self.state, pulses, missing_ok=True)
        except (ValueError, RuntimeError) as e:
            self.logger.warning(f"Computed windows not recomputed: {e}")
            self.state.computed_windows = {}
        settle_windows(self.state, pulses)
        self._update_results_display()
        users = sorted(self.state.user_windows)
        self.set_status(
            "Windows re-detected" + (f"; the operator's kept (User): {', '.join(users)}, "
                                     "Detect replaces them" if users else "")
        )

    def _save_params(self) -> None:
        """Save parameters from all forms to state as form-data dicts.

        Uses ``ignore_visibility=True`` to read all tabs regardless of
        which one is currently active in the QTabWidget.

        ``dyn:hasPulsePoints`` is the form's: the value the windows were
        detected with (:meth:`_apply_pulse_type_defaults` filled it from
        the striker unless the operator set one); when it differs from the
        computed one (the striker's 2L/C,
        :func:`~dynamat.mechanical.shpb.pipeline.computed_settings`) it is
        the operator's (``state.operator_settings``), else it is computed
        (typing 2L/C back drops the operator's); the other settings
        (``OV.PULSE_SETTINGS``) alike against their ontology defaults.
        The windows stay out of
        the form data: the writer records ``state.computed_windows`` and
        ``state.pulse_windows`` (the operator's where kept); a kept
        operator window whose computed window is missing gets one detected
        here.  Reflected detection is applied to the incident bar signal
        (same bar).
        """
        self._read_forms()
        pulses = self._active_pulse_types
        computed = computed_settings(self.state, self.ontology_manager, pulses)
        for pulse_type in pulses:
            for prop in OV.PULSE_SETTINGS:
                note_operator_setting(self.state, prop, self.state.detection_form_data[pulse_type].get(prop),
                                      computed, pulse_type)
        missing = [p for p in self.state.user_windows if p in pulses and p not in self.state.computed_windows]
        if missing:
            self.state.computed_windows.update(detect_windows(self.state, missing, missing_ok=True))
        settle_windows(self.state, pulses)

    def _read_forms(self) -> None:
        """Read every pulse's form into ``state.detection_form_data`` (with its applied series)."""
        for pulse_type in self._active_pulse_types:
            form_widget = self._pulse_forms[pulse_type]
            form_data = OV.zeros_kept(self.form_builder.get_form_data(
                form_widget, ignore_visibility=True
            ), OV.PULSE_SETTINGS)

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
        form_data = OV.zeros_kept(self.form_builder.get_form_data(
            form_widget, ignore_visibility=True
        ), OV.PULSE_SETTINGS)

        # Map ontology properties to PulseDetector kwargs
        points = form_number(form_data, "hasPulsePoints")
        params = {
            'pulse_points': int(round(float(points))) if points is not None else 15000,
            'k_trials': self._parse_k_trials(
                form_data.get(f"{DYN_NS}hasKTrials", "6000,4000,2000")
            ),
            'polarity': self._get_polarity_value(
                form_data.get(f"{DYN_NS}hasDetectionPolarity")
            ),
            'min_separation': as_int(form_number(form_data, "hasMinSeparation")),
        }

        # Detection parameters (passed to find_window)
        params['lower_bound'] = as_int(form_number(form_data, "hasDetectionLowerBound"))
        params['upper_bound'] = as_int(form_number(form_data, "hasDetectionUpperBound"))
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

            # Store results: the computed window, now in effect (detecting
            # accepts the method's window: an operator window is dropped)
            window = (int(window[0]), int(window[1]))
            self.state.computed_windows[pulse_type] = window
            self.state.user_windows.pop(pulse_type, None)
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
            text = f"[{window[0]:,} - {window[1]:,}] ({window[1]-window[0]:,} pts)"
            computed = self.state.computed_windows.get(pulse_type)
            if pulse_type in self.state.user_windows:
                # the operator's window, with the method's beside it
                text += (f"  User; computed [{computed[0]:,} - {computed[1]:,}]" if computed
                         else "  User; none detected")
            label.setText(text)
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
