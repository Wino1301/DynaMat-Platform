"""
Wizard page 7 — stress-strain calculation + science-trust-card metrics.

Role
----
Heaviest page in the wizard (1434 LOC). Runs
:class:`StressStrainCalculator` to produce the 1-wave (and 3-wave for
material tests) stress-strain curves plus all derived series (force,
displacement, particle velocity), enriches them with ontology
metadata (series type URIs, units, derivation provenance), and
populates the ``dyn:ScienceTrustCard`` DQV trust card with 29
contextual-validity metrics across 8 evaluation stages. Stage where
re-analysis from a loaded TTL is wired in.

Phase 5e will split this page: small reusable methods stay here;
genuinely cross-pathway pieces (stress-strain plot panel, trust-card
view) extract to ``analysis/shared/components/`` for reuse by the
calibration wizard.

Ontology Terms
--------------
- ``dyn:DataSeries`` (subclass ``dyn:ProcessedData``) — written for
  every derived series (stress, strain, force, displacement, …)
- ``dyn:hasAnalysisMethod`` — ``"1-wave"`` or ``"3-wave"``
- ``dyn:derivedFrom`` — provenance link from each processed series
  back to the windowed pulse it came from
- ``dyn:ScienceTrustCard`` — root DQV node with
  ``dqv:hasQualityMeasurement`` for every metric the page computes
- ``dqv:Metric`` individuals (``dyn:Metric_FBC_Plateau``, etc.) —
  measured against the test instance
- ``qudt:QuantityValue`` — every numeric field is a QV BNode
- ``qudt:relativeStandardUncertainty`` — propagated from specimen
  cross-section uncertainty into the derived series

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.stress_strain` — supplies
  :class:`StressStrainCalculator`
- :mod:`dynamat.mechanical.shpb.io.series_config` — supplies the
  enrichment metadata for every derived series
- :mod:`dynamat.ontology.query` — supplies
  :func:`extract_numeric_value` / :func:`extract_uncertainty_value`
- :mod:`dynamat.ontology.qudt` — supplies :class:`QUDTConverter`
  for direct unit conversions (e.g. ``unit:MicroSEC`` ↔ ``unit:SEC``)
"""

import logging
from typing import Optional, Dict

import numpy as np

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QGridLayout, QFrame,
    QTabWidget, QWidget, QScrollArea
)
from PyQt6.QtCore import Qt
from rdflib import Graph

from .base_page import BaseSHPBPage
from .....parsers import rdf_core
from ...shared.components import SignalSpec, multi_signal_specs, render_trust_card
from ......mechanical.shpb.core.stress_strain import StressStrainCalculator
from ......mechanical.shpb.io import build_calculator, build_series_graph
from ......mechanical.shpb.io.series_config import (
    get_series_metadata, get_windowed_series_metadata,
)
from ..constants import DYN_NS

logger = logging.getLogger(__name__)


class ResultsPage(BaseSHPBPage):
    # KG-bridge slot declarations. Reads alignment + every property
    # needed by StressStrainCalculator; writes the processed DataSeries
    # set + the ScienceTrustCard link.
    REQUIRES: tuple[str, ...] = (
        "dyn:hasAlignmentParams",
        "dyn:hasIncidentBar",
        "dyn:hasTransmissionBar",
        "dyn:performedOn",
    )
    PROVIDES: tuple[str, ...] = (
        "dyn:hasDataSeries",
        "dyn:hasScienceTrustCard",
    )

    """Results calculation page for SHPB analysis.

    Features:
    - Calculate 1-wave and 3-wave stress-strain curves
    - Evaluate 29 contextual validity metrics across 8 stages
    - Display Science Trust Card with fitness/diagnostic annotations
    - Visualize stress-strain plots
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Analysis Results")
        self.setSubTitle("Calculate stress-strain curves and evaluate contextual validity.")

        self.calculator: Optional[StressStrainCalculator] = None
        self._trust_card_layout: Optional[QVBoxLayout] = None
        self._stage_names: Dict[int, str] = self._load_stage_names()
        self._metric_tooltips: Dict[str, str] = self._load_metric_tooltips()

    def _load_stage_names(self) -> Dict[int, str]:
        """Load stage number → display name map from ontology gui annotations.

        Queries gui:hasFormGroup and gui:hasGroupOrder on dqv:Metric individuals
        to build the mapping.  Falls back to "Stage N" if the query fails.
        """
        stage_names: Dict[int, str] = {}
        try:
            graph = self.ontology_manager.graph
            results = graph.query("""
                PREFIX dqv: <http://www.w3.org/ns/dqv#>
                PREFIX gui: <https://dynamat.utep.edu/ontology/gui#>
                SELECT DISTINCT ?order ?group WHERE {
                    ?uri a dqv:Metric ;
                         gui:hasGroupOrder ?order ;
                         gui:hasFormGroup ?group .
                }
            """)
            for row in results:
                stage_names[int(row.order)] = str(row.group)
        except Exception as e:
            logger.debug(f"Could not load stage names from ontology: {e}")
        return stage_names

    def _load_metric_tooltips(self) -> Dict[str, str]:
        """Load metric labels and descriptions from ontology dqv:Metric individuals.

        Queries skos:prefLabel and rdfs:comment for all dyn:Metric_* individuals
        in a single SPARQL call and builds tooltip strings keyed by metric name.
        """
        tooltips = {}
        try:
            graph = self.ontology_manager.graph
            results = graph.query("""
                PREFIX dyn: <https://dynamat.utep.edu/ontology#>
                PREFIX dqv: <http://www.w3.org/ns/dqv#>
                PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
                PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
                SELECT ?uri ?label ?comment WHERE {
                    ?uri a dqv:Metric .
                    OPTIONAL { ?uri skos:prefLabel ?label }
                    OPTIONAL { ?uri rdfs:comment ?comment }
                }
            """)
            for row in results:
                uri = str(row.uri)
                # Extract metric name from URI: dyn:Metric_GDI -> GDI
                if '#Metric_' in uri:
                    name = uri.split('#Metric_')[1]
                    label = str(row.label) if row.label else name
                    comment = str(row.comment) if row.comment else ''
                    tooltips[name] = f"{label}\n\n{comment}" if comment else label
        except Exception as e:
            logger.debug(f"Could not load metric tooltips: {e}")
        return tooltips

    def _setup_ui(self) -> None:
        """Setup page UI with Science Trust Card panel."""
        layout = self._create_base_layout()

        # Create splitter
        splitter, left_layout, right_layout = self._create_splitter_layout()

        # Calculate button
        calc_btn = QPushButton("Calculate Results")
        calc_btn.clicked.connect(self._calculate_results)
        left_layout.addWidget(calc_btn)

        # Science Trust Card (scroll area, populated after calculation)
        trust_scroll = QScrollArea()
        trust_scroll.setWidgetResizable(True)
        trust_scroll.setFrameShape(QFrame.Shape.NoFrame)
        trust_container = QWidget()
        self._trust_card_layout = QVBoxLayout(trust_container)
        self._trust_card_layout.setContentsMargins(2, 2, 2, 2)
        self._trust_card_layout.setSpacing(4)
        placeholder = QLabel("Press 'Calculate Results' to evaluate metrics.")
        placeholder.setStyleSheet("color: gray; padding: 20px;")
        placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._trust_card_layout.addWidget(placeholder)
        self._trust_card_layout.addStretch()
        trust_scroll.setWidget(trust_container)
        left_layout.addWidget(trust_scroll, stretch=1)

        # Calculated characteristics (hardcoded for now - future ontology-driven)
        chars_group = self._create_group_box("Calculated Characteristics")
        chars_layout = QGridLayout(chars_group)

        # Specimen-test labels
        self._specimen_char_defs = [
            ("Peak Stress (1-wave):", "peak_stress_1w"),
            ("Peak Strain (1-wave):", "peak_strain_1w"),
            ("Max Strain Rate:", "max_strain_rate"),
            ("Flow Stress:", "flow_stress"),
        ]
        # Elastic-test labels
        self._elastic_char_defs = [
            ("Transmission Coefficient:", "transmission_coefficient"),
            ("Peak Bar Force (1-wave):", "peak_bar_force_1w"),
            ("Peak Particle Vel. (1-wave):", "peak_particle_velocity_1w"),
            ("Peak Displacement (1-wave):", "peak_displacement_1w"),
        ]

        self.char_labels = {}
        self._char_label_widgets = {}  # key → (QLabel, QLabel) for show/hide
        row = 0
        for label_text, key in self._specimen_char_defs + self._elastic_char_defs:
            lbl = QLabel(label_text)
            val = QLabel("--")
            chars_layout.addWidget(lbl, row, 0)
            chars_layout.addWidget(val, row, 1)
            self.char_labels[key] = val
            self._char_label_widgets[key] = (lbl, val)
            row += 1

        left_layout.addWidget(chars_group)

        # Right: Plots
        self.plot_tabs = QTabWidget()

        self.stress_strain_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Stress-Strain"
        )
        self.strain_rate_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Strain Rate"
        )
        self.stress_time_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Stress vs Time"
        )
        self.strain_time_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Strain vs Time"
        )
        self.particle_velocity_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Particle Velocity"
        )
        self.displacement_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Bar Displacement"
        )
        self.force_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Bar Force"
        )
        self.velocity_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Face Velocity"
        )
        self.sed_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Strain Energy Density"
        )
        self.power_density_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Power Density"
        )
        self.whr_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Work Hardening Rate"
        )
        self.geometry_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Specimen Geometry"
        )
        self.energy_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Absorbed Energy"
        )
        self.sea_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Specific Energy"
        )
        self.temp_rise_plot = self._create_plot(
            tab_widget=self.plot_tabs, tab_name="Adiabatic Temp Rise"
        )

        # Tab indices for elastic visibility control (order matches creation above)
        # 0=Stress-Strain, 1=Strain Rate, 2=Stress vs Time, 3=Strain vs Time,
        # 4=Particle Velocity, 5=Bar Displacement, 6=Bar Force, 7=Face Velocity, ...
        self._elastic_visible_tabs = {
            4,   # Particle Velocity
            5,   # Bar Displacement
            6,   # Bar Force
        }
        self._specimen_tab_count = self.plot_tabs.count()

        right_layout.addWidget(self.plot_tabs)

        layout.addWidget(splitter)
        self._add_status_area()

    def _on_page_ready(self) -> None:
        """Populate display if results already exist.

        Called by BaseSHPBPage.initializePage() after _clear_display().
        """
        self._configure_for_test_mode()
        if self.state.has_results():
            self._build_trust_card()
            self._update_plots()

    def _configure_for_test_mode(self) -> None:
        """Show/hide tabs and characteristic labels based on elastic vs specimen test."""
        is_elastic = self.state.is_elastic

        # Toggle plot tabs
        for idx in range(self._specimen_tab_count):
            self.plot_tabs.setTabVisible(idx, (idx in self._elastic_visible_tabs) if is_elastic else True)

        # Toggle characteristic labels
        specimen_keys = {k for _, k in self._specimen_char_defs}
        elastic_keys = {k for _, k in self._elastic_char_defs}
        for key, (lbl, val) in self._char_label_widgets.items():
            if is_elastic:
                visible = key in elastic_keys
            else:
                visible = key in specimen_keys
            lbl.setVisible(visible)
            val.setVisible(visible)

    def _clear_display(self) -> None:
        """Reset trust card, characteristic labels, and all plots."""
        # Reset characteristic labels
        for key in self.char_labels:
            self.char_labels[key].setText("--")

        # Reset trust card to placeholder
        if self._trust_card_layout:
            while self._trust_card_layout.count():
                item = self._trust_card_layout.takeAt(0)
                widget = item.widget()
                if widget:
                    widget.deleteLater()
            placeholder = QLabel("Press 'Calculate Results' to evaluate metrics.")
            placeholder.setStyleSheet("color: gray; padding: 20px;")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._trust_card_layout.addWidget(placeholder)
            self._trust_card_layout.addStretch()

        # Clear all plots
        for plot in [self.stress_strain_plot, self.strain_rate_plot,
                     self.stress_time_plot, self.strain_time_plot,
                     self.particle_velocity_plot, self.displacement_plot,
                     self.force_plot, self.velocity_plot, self.sed_plot,
                     self.power_density_plot, self.whr_plot,
                     self.geometry_plot, self.energy_plot,
                     self.sea_plot, self.temp_rise_plot]:
            if plot:
                plot.clear()
                plot.refresh()

    def validatePage(self) -> bool:
        """Validate before allowing Next."""
        if not self.state.has_results():
            self.show_warning(
                "Calculation Required",
                "Please calculate results before continuing."
            )
            return False

        # Record the page's RDF contribution; SHACL validation runs at
        # write-time on the merged final graph (export page).
        page_graph = self._build_page_graph()
        if page_graph is not None:
            self._record_page_graph(page_graph, page_key="results")

        return True

    def _build_page_graph(self) -> Optional[Graph]:
        """Build partial RDF graph for SHACL validation.

        Merges ScienceTrustCard instance with windowed + processed DataSeries
        and the processed AnalysisFile.

        Returns:
            RDF graph with all results instances, or None if no data.
        """
        if not self.state.metrics_form_data:
            return None

        try:
            # Build Science Trust Card graph
            card_graph = self._build_graph_from_form_data(
                self.state.metrics_form_data,
                f"{DYN_NS}ScienceTrustCard",
                "_val_trust_card",
            )

            # Build series graph (windowed + processed + analysis file)
            series_graph = self._build_series_graph()

            if series_graph and card_graph:
                for triple in series_graph:
                    card_graph.add(triple)

            return card_graph
        except Exception as e:
            self.logger.error(f"Failed to build validation graph: {e}")
            return None

    def _build_series_graph(self) -> Optional[Graph]:
        """Build the windowed + processed DataSeries graph.

        Thin wrapper over :func:`build_series_graph` (in
        ``mechanical.shpb.io``). Resolves the test ID, dispatches the
        helper, then assigns the returned URIs into state. Returns
        ``None`` on missing results or builder failure (caller logs).
        """
        if not self.state.calculation_results:
            return None

        test_id = (
            self.state.test_id
            or (f"{self.state.specimen_id}_SHPBTest" if self.state.specimen_id else "_val")
        )

        try:
            graph, processed_file_uri, windowed_uris, processed_uris = (
                build_series_graph(
                    results=self.state.calculation_results,
                    test_id=test_id,
                    is_elastic=self.state.is_elastic,
                    gauge_mapping=self.state.gauge_mapping,
                    raw_series_uris=self.state.raw_series_uris,
                    instance_writer=self._instance_writer,
                )
            )
        except Exception as e:
            self.logger.error(f"Failed to build series graph: {e}", exc_info=True)
            return None

        self.state.processed_file_uri = processed_file_uri
        self.state.windowed_series_uris.update(windowed_uris)
        self.state.processed_series_uris.update(processed_uris)
        return graph

    def _build_calculator(self):
        """Construct the calculator from state.

        Thin wrapper over :func:`build_calculator` (in
        ``mechanical.shpb.io``); the helper does the SI conversion
        and material-property lookup, the page just unpacks the
        wizard state.

        Returns
        -------
        tuple
            ``(calculator, incident, transmitted, reflected, time_si,
            converter)``. ``reflected`` is ``None`` for elastic tests.

        Raises
        ------
        ValueError
            Surfaced by :func:`build_calculator` when required
            equipment, specimen, or aligned-pulse data is missing.
        """
        return build_calculator(
            equipment=self.state.equipment_properties,
            specimen_data=self.state.specimen_data,
            aligned_pulses=self.state.aligned_pulses,
            time_vector=self.state.time_vector,
            ontology_manager=self.ontology_manager,
            is_elastic=self.state.is_elastic,
        )

    def _calculate_results(self) -> None:
        """Calculate stress-strain results."""
        self.show_progress()
        self.set_status("Calculating stress-strain curves...")

        try:
            self.calculator, incident, transmitted, reflected, time_si, converter = (
                self._build_calculator()
            )

            # Calculate results (all outputs in SI: Pa, m, 1/s, N)
            # For elastic tests, reflected is None → only bar-level results returned
            results_si = self.calculator.calculate(
                incident,
                transmitted,
                reflected,  # None for elastic tests
                time_si,
            )

            # Convert SI results back to series metadata display units
            # so downstream consumers (plots, CSV, labels) see familiar units
            series_meta = get_series_metadata(self.ontology_manager)
            windowed_meta = get_windowed_series_metadata(self.ontology_manager)

            # Map bare calculator keys to semantic windowed names for CSV/TTL
            _windowed_rename = {
                'time': 'time_windowed',
                'incident': 'incident_windowed',
                'transmitted': 'transmitted_windowed',
            }
            if not self.state.is_elastic:
                _windowed_rename['reflected'] = 'reflected_windowed'

            # Build two parallel dicts under the same windowed keys:
            #   * `results`     — display units (MegaPA / MilliM / MilliSEC / …)
            #     for plots, CSV export, characteristic labels.
            #   * `results_si`  — SI units (Pa / m / s / 1/s / K / N) — sole
            #     consumer is the metrics bridge.  Storing SI here lets
            #     `metrics.bridge.extract_metrics_inputs` read directly
            #     instead of trying to undo the display conversion.
            results = {}
            results_si_named = {}
            for key, arr in results_si.items():
                out_key = _windowed_rename.get(key, key)
                meta = series_meta.get(key) or windowed_meta.get(out_key)
                results_si_named[out_key] = arr
                if meta and meta.get('unit') and hasattr(arr, '__len__'):
                    results[out_key] = converter.array_from_si(arr, meta['unit'])
                else:
                    results[out_key] = arr  # scalars (uncertainties) pass through

            # Store both (display for downstream UI, SI for metrics)
            self.state.calculation_results = results
            self.state.calculation_results_si = results_si_named

            # Evaluate contextual validity metrics
            if self.state.is_elastic:
                # Elastic tests: reduced signal-quality metrics
                self.set_status("Evaluating elastic signal-quality metrics...")

                from dynamat.mechanical.shpb.metrics import evaluate_elastic
                from dynamat.mechanical.shpb.metrics.bridge import metrics_result_to_form_data

                _to_si = self.ontology_manager.domain_queries.convert_property_to_si

                equipment = self.state.equipment_properties or {}
                inc_bar = equipment.get('incident_bar', {})
                inc_gauge = equipment.get('incident_gauge', {})
                striker = equipment.get('striker_bar', {})

                # Build raw signals dict (only incident + transmitted for elastic)
                raw_inc = self.state.get_raw_signal('incident')
                raw_trs = self.state.get_raw_signal('transmitted')
                raw_signals = {}
                if raw_inc is not None:
                    raw_signals['incident'] = raw_inc
                if raw_trs is not None:
                    raw_signals['transmitted'] = raw_trs

                # DAQ metadata
                daq = getattr(self.state, 'daq_config', None) or {}
                inc_daq = daq.get('incident', {})
                from dynamat.ontology.query import extract_numeric_value as _env
                adc_fs = _env(inc_daq.get('adc_full_scale'))
                adc_bits_raw = inc_daq.get('adc_bits')
                adc_bits = int(adc_bits_raw) if adc_bits_raw is not None else None

                # Pulse boundaries from detection
                inc_window = self.state.pulse_windows.get('incident', (0, 0))

                metrics_result = evaluate_elastic(
                    raw_signals=raw_signals,
                    time=self.state.time_vector,
                    aligned_incident=self.state.aligned_pulses['incident'],
                    aligned_transmitted=self.state.aligned_pulses['transmitted'],
                    bar_diameter=_to_si(
                        inc_bar.get('diameter', 0.0) or 0.0, 'dyn:hasOriginalDiameter'),
                    bar_wave_speed=_to_si(
                        inc_bar.get('wave_speed', 0.0) or 0.0, 'dyn:hasWaveSpeed'),
                    striker_length=_to_si(
                        striker.get('length', 0.0) or 0.0, 'dyn:hasOriginalLength'),
                    gauge_to_specimen=_to_si(
                        inc_gauge.get('distance_from_specimen', 0.0) or 0.0,
                        'dyn:hasDistanceFromSpecimen'),
                    pulse_start_idx=inc_window[0],
                    pulse_end_idx=inc_window[1],
                    adc_full_scale=adc_fs,
                    adc_bits=adc_bits,
                )
                self.state.metrics_result = metrics_result

                test_uri = f"dyn:{self.state.test_id.replace('-', '_')}" if self.state.test_id else "dyn:_val_equipment"
                self.state.metrics_form_data = metrics_result_to_form_data(
                    metrics_result, test_uri, self.ontology_manager
                )
                self.logger.info(
                    f"Elastic metrics: {len(metrics_result.metrics)} evaluated"
                )
            else:
                # Standard test: full 29 metrics across 8 stages
                self.set_status("Evaluating contextual validity metrics...")

                from dynamat.mechanical.shpb.metrics import evaluate_all
                from dynamat.mechanical.shpb.metrics.bridge import (
                    extract_metrics_inputs, metrics_result_to_form_data
                )

                inputs = extract_metrics_inputs(self.state, self.ontology_manager)
                metrics_result = evaluate_all(**inputs)
                self.state.metrics_result = metrics_result

                # Convert to DQV form data for InstanceWriter serialization
                clean_id = self.state.specimen_id.replace('-', '_') if self.state.specimen_id else None
                test_uri = (
                    f"dyn:{clean_id}_SHPBTest"
                    if clean_id
                    else "dyn:_val_equipment"
                )
                self.state.metrics_form_data = metrics_result_to_form_data(
                    metrics_result, test_uri, self.ontology_manager
                )

            # Update display
            self._build_trust_card()
            self._update_plots()

            self.set_status("Calculation completed successfully")
            if self.state.metrics_result:
                mr = self.state.metrics_result
                self.logger.info(
                    f"Stress-strain calculation completed. "
                    f"Metrics: {len(mr.metrics)} evaluated, "
                    f"stages={mr.evaluation_stages_completed}, "
                    f"critical_failure={mr.critical_failure}"
                )
            else:
                self.logger.info("Elastic test calculation completed (no metrics)")

        except Exception as e:
            self.logger.error(f"Calculation failed: {e}")
            self.set_status(f"Error: {e}", is_error=True)
            self.show_error("Calculation Failed", str(e))

        finally:
            self.hide_progress()

    def _build_trust_card(self) -> None:
        """Render the Science Trust Card and refresh derived characteristics.

        Delegates DQV display to the shared :func:`render_trust_card`
        component; characteristics labels (page-specific) update after.
        """
        if not self.state.metrics_result or not self._trust_card_layout:
            return

        render_trust_card(
            self._trust_card_layout,
            result=self.state.metrics_result,
            stage_names=self._stage_names,
            metric_tooltips=self._metric_tooltips,
        )
        self._update_characteristics()

    def _update_characteristics(self) -> None:
        """Update calculated characteristics labels."""
        results = self.state.calculation_results
        if not results:
            return

        if self.state.is_elastic:
            self._update_elastic_characteristics(results)
        else:
            self._update_specimen_characteristics(results)

    def _update_specimen_characteristics(self, results: Dict) -> None:
        """Update characteristic labels for specimen tests."""
        stress_1w = results.get('stress_1w', [])
        strain_1w = results.get('strain_1w', [])
        strain_rate_1w = results.get('strain_rate_1w', [])

        if len(stress_1w) > 0:
            self.char_labels['peak_stress_1w'].setText(f"{np.max(np.abs(stress_1w)):.1f} MPa")

        if len(strain_1w) > 0:
            self.char_labels['peak_strain_1w'].setText(f"{np.max(np.abs(strain_1w)):.4f}")

        if len(strain_rate_1w) > 0:
            self.char_labels['max_strain_rate'].setText(f"{np.max(np.abs(strain_rate_1w)):.0f} /s")

        # Flow stress (simplified: use plateau region)
        if len(stress_1w) > 10:
            mid_start = len(stress_1w) // 4
            mid_end = 3 * len(stress_1w) // 4
            flow = np.mean(np.abs(stress_1w[mid_start:mid_end]))
            self.char_labels['flow_stress'].setText(f"{flow:.1f} MPa")

    def _update_elastic_characteristics(self, results: Dict) -> None:
        """Update characteristic labels for elastic bar-to-bar tests."""
        tc = results.get('transmission_coefficient', [])
        if len(tc) > 0:
            self.char_labels['transmission_coefficient'].setText(f"{tc[0]:.4f}")

        # Force is in N after unit conversion (series unit = unit:N)
        force_1w = results.get('bar_force_1w', [])
        if len(force_1w) > 0:
            peak_kn = np.max(np.abs(force_1w)) / 1e3
            self.char_labels['peak_bar_force_1w'].setText(f"{peak_kn:.2f} kN")

        # Particle velocity in m/s after unit conversion (series unit = unit:M-PER-SEC)
        pv_1w = results.get('particle_velocity_1w', [])
        if len(pv_1w) > 0:
            peak_v = np.max(np.abs(pv_1w))
            self.char_labels['peak_particle_velocity_1w'].setText(f"{peak_v:.4f} m/s")

        # Displacement in mm after SI→MilliM conversion
        disp_1w = results.get('bar_displacement_1w', [])
        if len(disp_1w) > 0:
            peak_mm = np.max(np.abs(disp_1w))
            self.char_labels['peak_displacement_1w'].setText(f"{peak_mm:.4f} mm")

    def _update_plots(self) -> None:
        """Update plots with results."""
        results = self.state.calculation_results
        if not results:
            return

        # Bar-level plots (always available)
        self._update_particle_velocity_plot(results)
        self._update_displacement_plot(results)
        self._update_force_plot(results)
        self._update_velocity_plot(results)

        # Specimen-dependent plots (skip for elastic tests)
        if not self.state.is_elastic:
            self._update_stress_strain_plot(results)
            self._update_strain_rate_plot(results)
            self._update_stress_time_plot(results)
            self._update_strain_time_plot(results)
            self._update_sed_plot(results)
            self._update_power_density_plot(results)
            self._update_whr_plot(results)
            self._update_geometry_plot(results)
            self._update_energy_plot(results)
            self._update_sea_plot(results)
            self._update_temp_rise_plot(results)

    # ------------------------------------------------------------------ #
    #  Plot helpers                                                        #
    # ------------------------------------------------------------------ #

    def _plot_time_series(
        self, plot, results: Dict, *,
        y_key: str,
        y_series_uri: str,
        true_prefix: str = 'true_',
        has_true: bool = True,
        unc_key: str = '',
        unc_color: str = 'blue',
        unc_label: str = 'systematic',
        label: str = 'plot',
    ) -> None:
        """Render a standard time-based 1w/3w plot with optional true curves.

        Args:
            plot: Plot widget (may be None).
            results: Calculation results dict.
            y_key: Base key for y data (e.g. 'stress' → looks up 'stress_1w', 'stress_3w').
            y_series_uri: Ontology URI for the y-axis (e.g. 'dyn:Stress').
            true_prefix: Prefix for true data keys (default 'true_').
            has_true: Whether to plot true 1w/3w variants.
            unc_key: Results key for relative uncertainty (empty to skip).
            unc_color: Fill colour for uncertainty band.
            unc_label: Label suffix for uncertainty band.
            label: Human-readable name for error logging.
        """
        if not plot:
            return
        try:
            time = results.get('time_windowed', results.get('time', []))
            if len(time) == 0:
                plot.plot_traces([])
                return

            signals: list[SignalSpec] = []

            # Engineering 1-wave (solid blue), optional uncertainty band
            y_1w = results.get(f'{y_key}_1w', [])
            if len(y_1w) > 0:
                rel_unc = results.get(unc_key, 0.0) if unc_key else 0.0
                uncertainty = None
                uncertainty_style = None
                if rel_unc > 0:
                    uncertainty = (y_1w * (1 - rel_unc), y_1w * (1 + rel_unc))
                    uncertainty_style = {
                        'color': unc_color, 'alpha': 0.12,
                        'label': f'\u00b1{rel_unc:.2%} {unc_label}',
                    }
                signals.append(SignalSpec(
                    label='1-wave', y=y_1w,
                    color='blue', linewidth=1.5,
                    uncertainty=uncertainty,
                    uncertainty_style=uncertainty_style,
                ))

            # Engineering 3-wave (dashed blue)
            y_3w = results.get(f'{y_key}_3w', [])
            if len(y_3w) > 0:
                signals.append(SignalSpec(
                    label='3-wave', y=y_3w,
                    color='blue', linestyle='--', linewidth=1.5, alpha=0.7,
                ))

            if has_true:
                t_1w = results.get(f'{true_prefix}{y_key}_1w', [])
                if len(t_1w) > 0:
                    signals.append(SignalSpec(
                        label='True 1-wave', y=t_1w,
                        color='red', linewidth=1.5,
                    ))
                t_3w = results.get(f'{true_prefix}{y_key}_3w', [])
                if len(t_3w) > 0:
                    signals.append(SignalSpec(
                        label='True 3-wave', y=t_3w,
                        color='red', linestyle='--', linewidth=1.5, alpha=0.7,
                    ))

            plot.plot_traces(multi_signal_specs(
                signals,
                default_x=time,
                x_series_uri='dyn:Time',
                y_series_uri=y_series_uri,
            ))
        except Exception as e:
            self.logger.error(f"Failed to update {label} plot: {e}")

    def _update_stress_strain_plot(self, results: Dict) -> None:
        """Update stress-strain plot (x = strain, not time)."""
        if not self.stress_strain_plot:
            return
        try:
            signals: list[SignalSpec] = []

            # Engineering 1-wave (with optional uncertainty band)
            strain_1w = results.get('strain_1w', [])
            stress_1w = results.get('stress_1w', [])
            if len(strain_1w) > 0 and len(stress_1w) > 0:
                rel_unc = results.get('relative_uncertainty_stress', 0.0)
                uncertainty = None
                uncertainty_style = None
                if rel_unc > 0:
                    uncertainty = (stress_1w * (1 - rel_unc), stress_1w * (1 + rel_unc))
                    uncertainty_style = {
                        'color': 'blue', 'alpha': 0.12,
                        'label': f'\u00b1{rel_unc:.2%} systematic',
                    }
                signals.append(SignalSpec(
                    label='1-wave', x=strain_1w, y=stress_1w,
                    color='blue', linewidth=2,
                    uncertainty=uncertainty,
                    uncertainty_style=uncertainty_style,
                ))

            # Engineering 3-wave
            strain_3w = results.get('strain_3w', [])
            stress_3w = results.get('stress_3w', [])
            if len(strain_3w) > 0 and len(stress_3w) > 0:
                signals.append(SignalSpec(
                    label='3-wave', x=strain_3w, y=stress_3w,
                    color='blue', linestyle='--', linewidth=2, alpha=0.7,
                ))

            # True curves
            for prefix, sfx in [('true_strain_1w', 'true_stress_1w'),
                                 ('true_strain_3w', 'true_stress_3w')]:
                xs = results.get(prefix, [])
                ys = results.get(sfx, [])
                is_3w = '3w' in prefix
                if len(xs) > 0 and len(ys) > 0:
                    signals.append(SignalSpec(
                        label=f"True ({'3-wave' if is_3w else '1-wave'})",
                        x=xs, y=ys,
                        color='red', linewidth=2,
                        linestyle='--' if is_3w else '-',
                        alpha=0.7 if is_3w else 1.0,
                    ))

            self.stress_strain_plot.plot_traces(multi_signal_specs(
                signals,
                x_series_uri='dyn:Strain',
                y_series_uri='dyn:Stress',
            ))
        except Exception as e:
            self.logger.error(f"Failed to update stress-strain plot: {e}")

    def _update_strain_rate_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.strain_rate_plot, results,
            y_key='strain_rate', y_series_uri='dyn:StrainRate',
            label='strain rate',
        )

    def _update_stress_time_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.stress_time_plot, results,
            y_key='stress', y_series_uri='dyn:Stress',
            unc_key='relative_uncertainty_stress',
            unc_label='area unc.', label='stress vs time',
        )

    def _update_strain_time_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.strain_time_plot, results,
            y_key='strain', y_series_uri='dyn:Strain',
            unc_key='relative_uncertainty_strain',
            unc_color='green', unc_label='height unc.',
            label='strain vs time',
        )

    def _update_particle_velocity_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.particle_velocity_plot, results,
            y_key='particle_velocity', y_series_uri='dyn:ParticleVelocity',
            has_true=False, label='particle velocity',
        )

    def _update_displacement_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.displacement_plot, results,
            y_key='bar_displacement', y_series_uri='dyn:BarDisplacement',
            has_true=False, label='bar displacement',
        )

    def _update_force_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.force_plot, results,
            y_key='bar_force', y_series_uri='dyn:BarForce',
            has_true=False, label='force',
        )

    def _update_velocity_plot(self, results: Dict) -> None:
        """Plot face velocities (analysis-independent, not 1w/3w split)."""
        if not self.velocity_plot:
            return
        try:
            time = results.get('time_windowed', results.get('time', []))
            if len(time) == 0:
                self.velocity_plot.plot_traces([])
                return

            signals: list[SignalSpec] = []
            for key, label, color, ls in [
                ('input_face_velocity', 'Input face', 'blue', '-'),
                ('output_face_velocity', 'Output face', 'red', '-'),
                ('deformation_velocity', 'Deformation', 'green', '--'),
            ]:
                y = results.get(key, [])
                if len(y) == 0:
                    continue
                signals.append(SignalSpec(
                    label=label, y=y,
                    color=color, linestyle=ls, linewidth=1.5,
                    # Anchor the y-axis off the input-face series.
                    y_series_uri='dyn:InputFaceVelocity' if key == 'input_face_velocity' else None,
                ))

            self.velocity_plot.plot_traces(multi_signal_specs(
                signals, default_x=time, x_series_uri='dyn:Time',
            ))
        except Exception as e:
            self.logger.error(f"Failed to update velocity plot: {e}")

    def _update_sed_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.sed_plot, results,
            y_key='strain_energy_density',
            y_series_uri='dyn:StrainEnergyDensity',
            has_true=False,
            unc_key='relative_uncertainty_sed',
            label='strain energy density',
        )

    def _update_power_density_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.power_density_plot, results,
            y_key='power_density',
            y_series_uri='dyn:PowerDensity',
            has_true=False,
            unc_key='relative_uncertainty_power_density',
            label='power density',
        )

    def _update_whr_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.whr_plot, results,
            y_key='work_hardening_rate',
            y_series_uri='dyn:WorkHardeningRate',
            has_true=False,
            unc_key='relative_uncertainty_whr',
            label='work hardening rate',
        )

    def _update_geometry_plot(self, results: Dict) -> None:
        """Plot instantaneous length and area on a shared time axis."""
        if not self.geometry_plot:
            return
        try:
            time = results.get('time_windowed', results.get('time', []))
            if len(time) == 0:
                self.geometry_plot.plot_traces([])
                return

            signals: list[SignalSpec] = []
            for key, label, color, ls in [
                ('instantaneous_length_1w', 'Length 1-wave', 'blue', '-'),
                ('instantaneous_length_3w', 'Length 3-wave', 'blue', '--'),
                ('instantaneous_area_1w', 'Area 1-wave', 'red', '-'),
                ('instantaneous_area_3w', 'Area 3-wave', 'red', '--'),
            ]:
                y = results.get(key, [])
                if len(y) == 0:
                    continue
                signals.append(SignalSpec(
                    label=label, y=y,
                    color=color, linestyle=ls, linewidth=1.5,
                    alpha=0.7 if ls == '--' else 1.0,
                    y_series_uri='dyn:InstantaneousLength' if key == 'instantaneous_length_1w' else None,
                ))

            self.geometry_plot.plot_traces(multi_signal_specs(
                signals, default_x=time, x_series_uri='dyn:Time',
            ))
        except Exception as e:
            self.logger.error(f"Failed to update geometry plot: {e}")

    def _update_energy_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.energy_plot, results,
            y_key='total_absorbed_energy',
            y_series_uri='dyn:TotalAbsorbedEnergy',
            has_true=False,
            unc_key='relative_uncertainty_total_energy',
            label='absorbed energy',
        )

    def _update_sea_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.sea_plot, results,
            y_key='specific_energy_absorption',
            y_series_uri='dyn:SpecificEnergyAbsorption',
            has_true=False,
            unc_key='relative_uncertainty_sea',
            label='specific energy absorption',
        )

    def _update_temp_rise_plot(self, results: Dict) -> None:
        self._plot_time_series(
            self.temp_rise_plot, results,
            y_key='adiabatic_temp_rise',
            y_series_uri='dyn:AdiabaticTemperatureRise',
            has_true=False,
            unc_key='relative_uncertainty_temp_rise',
            label='adiabatic temperature rise',
        )
