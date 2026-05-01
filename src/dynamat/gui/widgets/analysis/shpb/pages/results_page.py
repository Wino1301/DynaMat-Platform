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
import math
from typing import Optional, Dict

import numpy as np

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QGridLayout, QFrame,
    QTabWidget, QWidget, QScrollArea
)
from PyQt6.QtCore import Qt
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from .base_page import BaseSHPBPage
from .....parsers import rdf_core
from ......mechanical.shpb.core.stress_strain import StressStrainCalculator
from ......ontology.query import extract_numeric_value, extract_uncertainty_value
from ......ontology.qudt import QUDTConverter  # direct unit conversions (e.g. unit:MicroSEC)
from ......mechanical.shpb.io.series_config import (
    get_series_metadata, get_windowed_series_metadata,
    SHPB_DERIVATION_MAP, UNCERTAINTY_KEY_MAP,
)
from ..constants import DYN_NS

logger = logging.getLogger(__name__)

# Display tier → color (presentation concern — stays hardcoded)
_TIER_COLORS = {
    'Pass': '#2e7d32',
    'Acceptable': '#f9a825',
    'Failed': '#c62828',
    'Critical': '#6a1b9a',
    'Skipped': '#757575',
    'Informational': '#1565c0',
}


def _tier_color(tier: str) -> str:
    """Map display tier to hex color."""
    return _TIER_COLORS.get(tier, '#c62828')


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

        # Run SHACL validation on Science Trust Card graph
        validation_graph = self._build_validation_graph()
        if validation_graph and not self._validate_page_data(
            validation_graph, page_key="results"
        ):
            return False

        return True

    def _build_validation_graph(self) -> Optional[Graph]:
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

    @staticmethod
    def _add_data_series(g, writer, form_data, meta, instance_id):
        """Create a DataSeries instance and declare its SeriesType.

        Wraps ``writer.create_single_instance`` and adds the second
        ``rdf:type dyn:DataSeries`` plus the SeriesType declaration
        needed for SHACL validation.
        """
        DYN = Namespace(DYN_NS)
        ref = writer.create_single_instance(
            g, form_data, f"{DYN_NS}ProcessedData", instance_id
        )
        g.add((ref, RDF.type, DYN.DataSeries))
        g.add((URIRef(meta['series_type']), RDF.type, DYN.SeriesType))
        return ref

    def _build_series_graph(self) -> Optional[Graph]:
        """Build RDF graph for windowed + processed DataSeries and AnalysisFile.

        Creates:
        - 1 processed AnalysisFile instance
        - 4 windowed DataSeries (time, incident, transmitted, reflected)
        - N processed DataSeries (all calculator outputs matched in series_metadata)

        All metadata is ontology-driven via get_series_metadata() and
        get_windowed_series_metadata().

        Returns:
            RDF graph with all series instances, or None on error.
        """
        if not self.state.calculation_results:
            return None

        try:
            DYN = Namespace(DYN_NS)
            writer = self._instance_writer
            g = Graph()
            rdf_core.setup_namespaces(g, writer.ns_manager)

            test_id = (
                self.state.test_id
                or (f"{self.state.specimen_id}_SHPBTest" if self.state.specimen_id else "_val")
            )

            results = self.state.calculation_results

            # Build CSV column position lookup from results dict
            # (dict insertion order = CSV column order in export)
            csv_col_lookup = {
                k: idx for idx, (k, v) in enumerate(results.items())
                if hasattr(v, '__len__')
            }

            # Determine data point count from results
            first_key = next(iter(results))
            n_points = len(results[first_key])

            # ---- Processed AnalysisFile ----
            processed_file_form = {
                f"{DYN_NS}hasFilePath": "processed_results.csv",
                f"{DYN_NS}hasFileFormat": "csv",
                f"{DYN_NS}hasDataPointCount": n_points,
                f"{DYN_NS}hasColumnCount": len(results),
            }
            processed_file_ref = writer.create_single_instance(
                g, processed_file_form, f"{DYN_NS}AnalysisFile",
                f"{test_id}_processed_csv"
            )
            self.state.processed_file_uri = str(processed_file_ref)

            # ---- Windowed DataSeries ----
            windowed_meta = get_windowed_series_metadata()

            # Skip reflected_windowed for elastic bar-to-bar tests
            if self.state.is_elastic:
                windowed_meta = {
                    k: v for k, v in windowed_meta.items()
                    if k != 'reflected_windowed'
                }

            # Gauge URI mapping for windowed series
            inc_gauge = self.state.gauge_mapping.get('incident')
            tra_gauge = self.state.gauge_mapping.get('transmitted')
            gauge_for_windowed = {
                'incident_windowed': inc_gauge,
                'transmitted_windowed': tra_gauge,
                'reflected_windowed': inc_gauge,  # Reflected is on incident bar
            }

            for series_name, meta in windowed_meta.items():
                raw_source = meta.get('raw_source')
                raw_uri = self.state.raw_series_uris.get(raw_source) if raw_source else None

                form_data: Dict = {
                    f"{DYN_NS}hasSeriesType": meta['series_type'],
                    f"{DYN_NS}hasColumnName": series_name,
                    f"{DYN_NS}hasLegendName": meta['legend_name'],
                    f"{DYN_NS}hasDataFile": str(processed_file_ref),
                    f"{DYN_NS}hasDataPointCount": n_points,
                    f"{DYN_NS}hasProcessingMethod": "Pulse windowing and segmentation",
                    f"{DYN_NS}hasFilterApplied": False,
                }
                if meta.get('unit'):
                    form_data[f"{DYN_NS}hasSeriesUnit"] = meta['unit']
                if meta.get('quantity_kind'):
                    form_data[f"{DYN_NS}hasQuantityKind"] = meta['quantity_kind']
                if raw_uri:
                    form_data[f"{DYN_NS}derivedFrom"] = raw_uri

                # Strain gauge link
                gauge_uri = gauge_for_windowed.get(series_name)
                if gauge_uri and meta.get('requires_gauge'):
                    form_data[f"{DYN_NS}measuredBy"] = gauge_uri

                # Use actual CSV column position from results dict order
                form_data[f"{DYN_NS}hasColumnIndex"] = csv_col_lookup.get(
                    series_name, 0
                )

                ref = self._add_data_series(
                    g, writer, form_data, meta, f"{test_id}_{series_name}"
                )
                self.state.windowed_series_uris[series_name] = str(ref)

            # ---- Processed DataSeries (16 instances) ----
            QUDT = Namespace("http://qudt.org/schema/qudt/")
            series_meta = get_series_metadata()

            for col_name, data_array in results.items():
                # Skip windowed columns - already handled above
                if col_name.endswith('_windowed'):
                    continue

                meta = series_meta.get(col_name)
                if not meta:
                    continue

                # Determine analysis method and base series name
                if col_name.endswith('_1w'):
                    method = '1-wave'
                    base_name = col_name[:-3]
                elif col_name.endswith('_3w'):
                    method = '3-wave'
                    base_name = col_name[:-3]
                else:
                    method = meta.get('analysis_method')
                    base_name = col_name

                # Build derivedFrom from SHPB_DERIVATION_MAP
                derived_uris = []
                sources = []
                if method:
                    sources = SHPB_DERIVATION_MAP.get(method, {}).get(base_name, [])
                if not sources:
                    # Face velocities are analysis-independent
                    sources = SHPB_DERIVATION_MAP.get('face_velocities', {}).get(base_name, [])
                for source in sources:
                    w_key = f"{source}_windowed"
                    if w_key in self.state.windowed_series_uris:
                        derived_uris.append(self.state.windowed_series_uris[w_key])

                form_data: Dict = {
                    f"{DYN_NS}hasSeriesType": meta['series_type'],
                    f"{DYN_NS}hasLegendName": meta['legend_name'],
                    f"{DYN_NS}hasColumnName": col_name,
                    f"{DYN_NS}hasDataFile": str(processed_file_ref),
                    f"{DYN_NS}hasDataPointCount": len(data_array),
                    f"{DYN_NS}hasProcessingMethod": "SHPB stress-strain calculation",
                    f"{DYN_NS}hasFilterApplied": False,
                }
                if meta.get('unit'):
                    form_data[f"{DYN_NS}hasSeriesUnit"] = meta['unit']
                if meta.get('quantity_kind'):
                    form_data[f"{DYN_NS}hasQuantityKind"] = meta['quantity_kind']
                if method:
                    form_data[f"{DYN_NS}hasAnalysisMethod"] = method

                # derivedFrom: single or multiple
                if len(derived_uris) == 1:
                    form_data[f"{DYN_NS}derivedFrom"] = derived_uris[0]
                elif len(derived_uris) > 1:
                    form_data[f"{DYN_NS}derivedFrom"] = derived_uris

                # Use actual CSV column position from results dict order
                form_data[f"{DYN_NS}hasColumnIndex"] = csv_col_lookup.get(
                    col_name, 0
                )

                ref = self._add_data_series(
                    g, writer, form_data, meta, f"{test_id}_{col_name}"
                )

                # Attach relative uncertainty from calculator
                unc_result_key = UNCERTAINTY_KEY_MAP.get(base_name)
                if unc_result_key:
                    rel_unc = results.get(unc_result_key, 0.0)
                    if isinstance(rel_unc, (int, float)) and rel_unc > 0:
                        g.add((ref, QUDT.relativeStandardUncertainty,
                               Literal(float(rel_unc), datatype=XSD.double)))

                self.state.processed_series_uris[col_name] = str(ref)

            self.logger.info(
                f"Built series graph: {len(self.state.windowed_series_uris)} windowed, "
                f"{len(self.state.processed_series_uris)} processed"
            )
            return g

        except Exception as e:
            self.logger.error(f"Failed to build series graph: {e}", exc_info=True)
            return None

    def _build_calculator(self):
        """Extract inputs from state and build a StressStrainCalculator.

        Reads equipment, specimen, material, and gauge properties from
        ``self.state``, converts everything to SI, and returns the
        calculator plus the aligned pulses and SI time vector.

        Returns:
            Tuple of (calculator, incident, transmitted, reflected, time_si, converter).

        Raises:
            ValueError: If required properties are missing.
        """
        # ---- Equipment ----
        equipment = self.state.equipment_properties
        if not equipment:
            raise ValueError("Equipment properties not available")

        bar_area = extract_numeric_value(
            equipment.get('incident_bar', {}).get('cross_section'))
        bar_wave_speed = extract_numeric_value(
            equipment.get('incident_bar', {}).get('wave_speed'))
        bar_modulus = extract_numeric_value(
            equipment.get('incident_bar', {}).get('elastic_modulus'))
        if not all([bar_area, bar_wave_speed, bar_modulus]):
            raise ValueError("Missing bar properties")

        # ---- Specimen geometry (skip for elastic tests) ----
        specimen_data = self.state.specimen_data or {}
        specimen_area = None
        specimen_height = None
        specimen_area_unc = 0.0
        specimen_height_unc = 0.0
        specimen_density = None
        specimen_density_unc = 0.0
        specimen_cp = None
        specimen_cp_unc = 0.0

        if not self.state.is_elastic:
            specimen_area = extract_numeric_value(
                specimen_data.get(f'{DYN_NS}hasOriginalCrossSection'))
            specimen_height = extract_numeric_value(
                specimen_data.get(f'{DYN_NS}hasOriginalHeight'))
            if not specimen_area or not specimen_height:
                raise ValueError("Missing specimen dimensions")

            specimen_area_unc = extract_uncertainty_value(
                specimen_data.get(f'{DYN_NS}hasOriginalCrossSection')) or 0.0
            specimen_height_unc = extract_uncertainty_value(
                specimen_data.get(f'{DYN_NS}hasOriginalHeight')) or 0.0

            # ---- Material properties (density, Cp) ----
            material_uri = specimen_data.get(f'{DYN_NS}hasMaterial')
            if material_uri:
                from .....mechanical.shpb.io.specimen_loader import SpecimenLoader
                _loader = SpecimenLoader(self.ontology_manager)
                mat_props = _loader.get_multiple_properties(
                    material_uri, ['hasDensity', 'hasSpecificHeat']
                )
                specimen_density = mat_props.get('hasDensity')
                specimen_cp = mat_props.get('hasSpecificHeat')
                if specimen_density is not None:
                    unc = _loader.get_property_uncertainty(material_uri, 'hasDensity')
                    if unc is not None:
                        specimen_density_unc = unc
                if specimen_cp is not None:
                    unc = _loader.get_property_uncertainty(material_uri, 'hasSpecificHeat')
                    if unc is not None:
                        specimen_cp_unc = unc

        # ---- Aligned pulses ----
        incident = self.state.aligned_pulses.get('incident')
        transmitted = self.state.aligned_pulses.get('transmitted')
        reflected = self.state.aligned_pulses.get('reflected')  # None for elastic
        if incident is None or transmitted is None:
            raise ValueError("Aligned pulses not available")
        if not self.state.is_elastic and reflected is None:
            raise ValueError("Reflected aligned pulse not available")

        # ---- Gauge params & uncertainties ----
        inc_gauge_unc = equipment.get('incident_gauge', {}).get('uncertainties')
        trs_gauge_unc = equipment.get('transmission_gauge', {}).get('uncertainties')

        def _gauge_params(gauge_dict):
            if not gauge_dict.get('gauge_factor'):
                return None
            return {
                'gauge_factor': gauge_dict.get('gauge_factor'),
                'gauge_res': gauge_dict.get('gauge_resistance'),
                'cal_voltage': gauge_dict.get('calibration_voltage'),
                'cal_resistance': gauge_dict.get('calibration_resistance'),
            }

        inc_gauge_params = _gauge_params(equipment.get('incident_gauge', {}))
        trs_gauge_params = _gauge_params(equipment.get('transmission_gauge', {}))

        # ---- Bar uncertainties ----
        inc_bar = equipment.get('incident_bar', {})
        bar_area_unc = inc_bar.get('cross_section_unc', 0.0)
        bar_modulus_unc = inc_bar.get('elastic_modulus_unc', 0.0)
        bar_wave_speed_unc = inc_bar.get('wave_speed_unc', 0.0)

        # ---- SI conversion via DomainQueries façade ----
        to_si = self.ontology_manager.domain_queries.convert_property_to_si
        # Direct-unit converter for callers that already know the unit URI
        # (time vector in unit:MilliSEC; series metadata units for results).
        converter = QUDTConverter(self.ontology_manager.qudt_manager)

        def _to_si_optional(val, unc, prop):
            """Convert value + uncertainty to SI; returns (val_si, unc_si)."""
            if val is None:
                return None, 0.0
            v = to_si(float(val), prop)
            u = to_si(float(unc), prop) if unc > 0 else 0.0
            return v, u

        density_si, density_unc_si = _to_si_optional(
            specimen_density, specimen_density_unc, 'dyn:hasDensity')
        cp_si, cp_unc_si = _to_si_optional(
            specimen_cp, specimen_cp_unc, 'dyn:hasSpecificHeat')

        def _unc_si(val, prop):
            return to_si(float(val), prop) if val else 0.0

        # Specimen dimensions → SI (None for elastic tests)
        specimen_area_si = (
            to_si(float(specimen_area), 'dyn:hasOriginalCrossSection')
            if specimen_area else None
        )
        specimen_height_si = (
            to_si(float(specimen_height), 'dyn:hasOriginalHeight')
            if specimen_height else None
        )

        calculator = StressStrainCalculator(
            bar_area=to_si(float(bar_area), 'dyn:hasOriginalCrossSection'),
            bar_wave_speed=to_si(float(bar_wave_speed), 'dyn:hasWaveSpeed'),
            bar_elastic_modulus=to_si(float(bar_modulus), 'dyn:hasElasticModulus'),
            specimen_area=specimen_area_si,
            specimen_height=specimen_height_si,
            strain_scale_factor=1.0,
            use_voltage_input=True,
            incident_reflected_gauge_params=inc_gauge_params,
            transmitted_gauge_params=trs_gauge_params,
            incident_reflected_gauge_uncertainties=inc_gauge_unc,
            transmitted_gauge_uncertainties=trs_gauge_unc,
            bar_area_uncertainty=_unc_si(bar_area_unc, 'dyn:hasOriginalCrossSection'),
            bar_elastic_modulus_uncertainty=_unc_si(bar_modulus_unc, 'dyn:hasElasticModulus'),
            bar_wave_speed_uncertainty=_unc_si(bar_wave_speed_unc, 'dyn:hasWaveSpeed'),
            specimen_area_uncertainty=_unc_si(specimen_area_unc, 'dyn:hasOriginalCrossSection') if specimen_area else 0.0,
            specimen_height_uncertainty=_unc_si(specimen_height_unc, 'dyn:hasOriginalHeight') if specimen_height else 0.0,
            specimen_density=density_si,
            specimen_specific_heat=cp_si,
            specimen_density_uncertainty=density_unc_si,
            specimen_specific_heat_uncertainty=cp_unc_si,
        )

        time_si = converter.array_to_si(self.state.time_vector, 'unit:MilliSEC')
        return calculator, incident, transmitted, reflected, time_si, converter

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
            series_meta = get_series_metadata()
            windowed_meta = get_windowed_series_metadata()

            # Map bare calculator keys to semantic windowed names for CSV/TTL
            _windowed_rename = {
                'time': 'time_windowed',
                'incident': 'incident_windowed',
                'transmitted': 'transmitted_windowed',
            }
            if not self.state.is_elastic:
                _windowed_rename['reflected'] = 'reflected_windowed'

            results = {}
            for key, arr in results_si.items():
                out_key = _windowed_rename.get(key, key)
                meta = series_meta.get(key) or windowed_meta.get(out_key)
                if meta and meta.get('unit') and hasattr(arr, '__len__'):
                    results[out_key] = converter.array_from_si(arr, meta['unit'])
                else:
                    results[out_key] = arr  # scalars (uncertainties) pass through

            # Store results (flat dict for backward compat)
            self.state.calculation_results = results

            # Evaluate contextual validity metrics
            if self.state.is_elastic:
                # Elastic tests: reduced signal-quality metrics
                self.set_status("Evaluating elastic signal-quality metrics...")

                from .....mechanical.shpb.metrics import evaluate_elastic
                from .....mechanical.shpb.metrics.bridge import metrics_result_to_form_data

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
                from .....ontology.query import extract_numeric_value as _env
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
                    metrics_result, test_uri
                )
                self.logger.info(
                    f"Elastic metrics: {len(metrics_result.metrics)} evaluated"
                )
            else:
                # Standard test: full 29 metrics across 8 stages
                self.set_status("Evaluating contextual validity metrics...")

                from .....mechanical.shpb.metrics import evaluate_all
                from .....mechanical.shpb.metrics.bridge import (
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
                    metrics_result, test_uri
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
        """Build the Science Trust Card display from MetricsResult.

        Dynamically populates the trust card scroll area with:
        - Critical failure banner (if applicable)
        - Fitness annotation chips (green)
        - Diagnostic annotation chips (orange/red)
        - Metrics grouped by evaluation stage with color-coded assessments
        """
        if not self.state.metrics_result or not self._trust_card_layout:
            return

        result = self.state.metrics_result

        # Clear existing content
        while self._trust_card_layout.count():
            child = self._trust_card_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        # Critical failure banner
        if result.critical_failure:
            banner = QLabel("CRITICAL FAILURE — Signal integrity compromised")
            banner.setStyleSheet(
                "background-color: #c62828; color: white; padding: 8px; "
                "font-weight: bold; border-radius: 4px;"
            )
            banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._trust_card_layout.addWidget(banner)

        # Stages completed
        stages_label = QLabel(
            f"Evaluation: {result.evaluation_stages_completed}/8 stages completed"
        )
        stages_label.setStyleSheet("color: gray; padding: 2px;")
        self._trust_card_layout.addWidget(stages_label)

        # Fitness annotations (green chips)
        if result.fitness_annotations:
            fitness_group = self._create_group_box("Fitness for Purpose")
            fitness_layout = QVBoxLayout(fitness_group)
            fitness_text = "  ".join(
                f'<span style="background-color: #2e7d32; color: white; '
                f'padding: 2px 6px; border-radius: 3px;">{a}</span>'
                for a in result.fitness_annotations
            )
            fitness_label = QLabel(fitness_text)
            fitness_label.setTextFormat(Qt.TextFormat.RichText)
            fitness_label.setWordWrap(True)
            fitness_layout.addWidget(fitness_label)
            self._trust_card_layout.addWidget(fitness_group)

        # Diagnostic annotations (orange chips)
        if result.diagnostic_annotations:
            diag_group = self._create_group_box("Diagnostics")
            diag_layout = QVBoxLayout(diag_group)
            diag_text = "  ".join(
                f'<span style="background-color: #e65100; color: white; '
                f'padding: 2px 6px; border-radius: 3px;">{a}</span>'
                for a in result.diagnostic_annotations
            )
            diag_label = QLabel(diag_text)
            diag_label.setTextFormat(Qt.TextFormat.RichText)
            diag_label.setWordWrap(True)
            diag_layout.addWidget(diag_label)
            self._trust_card_layout.addWidget(diag_group)

        # Metrics grouped by stage
        metrics_by_stage: Dict[int, list] = {}
        for name, metric in result.metrics.items():
            metrics_by_stage.setdefault(metric.stage, []).append(metric)

        for stage_num in sorted(metrics_by_stage.keys()):
            stage_metrics = metrics_by_stage[stage_num]
            stage_name = self._stage_names.get(stage_num, f"Stage {stage_num}")

            group = self._create_group_box(f"Stage {stage_num}: {stage_name}")
            grid = QGridLayout(group)
            grid.setColumnStretch(1, 1)

            for row, metric in enumerate(stage_metrics):
                # Metric name with ontology tooltip
                name_label = QLabel(metric.name)
                name_label.setStyleSheet("font-weight: bold;")
                tooltip = self._metric_tooltips.get(metric.name)
                if tooltip:
                    name_label.setToolTip(tooltip)
                grid.addWidget(name_label, row, 0)

                # Value
                if metric.skipped:
                    val_text = f"Skipped"
                    if metric.skip_reason:
                        val_text += f" ({metric.skip_reason})"
                elif isinstance(metric.value, float) and math.isnan(metric.value):
                    val_text = "N/A"
                elif isinstance(metric.value, float):
                    if metric.unit == "unit:SEC":
                        # Display time in ms for readability
                        val_text = f"{metric.value * 1000:.4f} ms"
                        if metric.uncertainty is not None:
                            val_text += f" \u00b1 {metric.uncertainty * 1000:.4f}"
                    else:
                        val_text = f"{metric.value:.4f}"
                        if metric.uncertainty is not None:
                            val_text += f" \u00b1 {metric.uncertainty:.4f}"
                else:
                    val_text = str(metric.value)

                val_label = QLabel(val_text)
                grid.addWidget(val_label, row, 1)

                # Assessment tier badge
                tier = metric.tier if metric.tier else ("Skipped" if metric.skipped else "Failed")
                color = _tier_color(tier)
                badge = QLabel(tier)
                badge.setStyleSheet(
                    f"color: {color}; font-weight: bold; padding: 1px 4px;"
                )
                badge.setToolTip(metric.assessment)
                grid.addWidget(badge, row, 2)

            self._trust_card_layout.addWidget(group)

        self._trust_card_layout.addStretch()

        # Update calculated characteristics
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
            plot.clear()
            time = results.get('time_windowed', results.get('time', []))
            if len(time) == 0:
                return

            # Engineering 1-wave (solid blue)
            y_1w = results.get(f'{y_key}_1w', [])
            if len(y_1w) > 0:
                plot.add_ontology_trace(
                    time[:len(y_1w)], y_1w,
                    x_series_type_uri='dyn:Time',
                    y_series_type_uri=y_series_uri,
                    label="1-wave", color="blue", linewidth=1.5,
                )
                # Optional uncertainty band
                if unc_key:
                    rel_unc = results.get(unc_key, 0.0)
                    if rel_unc > 0:
                        plot.fill_between(
                            time[:len(y_1w)],
                            y_1w * (1 - rel_unc),
                            y_1w * (1 + rel_unc),
                            color=unc_color, alpha=0.12,
                            label=f'\u00b1{rel_unc:.2%} {unc_label}',
                        )

            # Engineering 3-wave (dashed blue)
            y_3w = results.get(f'{y_key}_3w', [])
            if len(y_3w) > 0:
                plot.add_trace(
                    time[:len(y_3w)], y_3w,
                    label="3-wave", color="blue",
                    linestyle='--', linewidth=1.5, alpha=0.7,
                )

            if has_true:
                # True 1-wave (solid red)
                t_1w = results.get(f'{true_prefix}{y_key}_1w', [])
                if len(t_1w) > 0:
                    plot.add_trace(
                        time[:len(t_1w)], t_1w,
                        label="True 1-wave", color="red", linewidth=1.5,
                    )
                # True 3-wave (dashed red)
                t_3w = results.get(f'{true_prefix}{y_key}_3w', [])
                if len(t_3w) > 0:
                    plot.add_trace(
                        time[:len(t_3w)], t_3w,
                        label="True 3-wave", color="red",
                        linestyle='--', linewidth=1.5, alpha=0.7,
                    )

            plot.enable_grid()
            plot.enable_legend()
            plot.refresh()
        except Exception as e:
            self.logger.error(f"Failed to update {label} plot: {e}")

    def _update_stress_strain_plot(self, results: Dict) -> None:
        """Update stress-strain plot (x = strain, not time)."""
        if not self.stress_strain_plot:
            return
        try:
            self.stress_strain_plot.clear()

            # Engineering 1-wave
            strain_1w = results.get('strain_1w', [])
            stress_1w = results.get('stress_1w', [])
            if len(strain_1w) > 0 and len(stress_1w) > 0:
                self.stress_strain_plot.add_ontology_trace(
                    strain_1w, stress_1w,
                    x_series_type_uri='dyn:Strain',
                    y_series_type_uri='dyn:Stress',
                    label="1-wave", color="blue", linewidth=2,
                )
                rel_unc = results.get('relative_uncertainty_stress', 0.0)
                if rel_unc > 0:
                    self.stress_strain_plot.fill_between(
                        strain_1w,
                        stress_1w * (1 - rel_unc),
                        stress_1w * (1 + rel_unc),
                        color='blue', alpha=0.12,
                        label=f'\u00b1{rel_unc:.2%} systematic',
                    )

            # Engineering 3-wave
            strain_3w = results.get('strain_3w', [])
            stress_3w = results.get('stress_3w', [])
            if len(strain_3w) > 0 and len(stress_3w) > 0:
                self.stress_strain_plot.add_trace(
                    strain_3w, stress_3w,
                    label="3-wave", color="blue",
                    linestyle='--', linewidth=2, alpha=0.7,
                )

            # True curves
            for prefix, sfx in [('true_strain_1w', 'true_stress_1w'),
                                 ('true_strain_3w', 'true_stress_3w')]:
                xs = results.get(prefix, [])
                ys = results.get(sfx, [])
                is_3w = '3w' in prefix
                if len(xs) > 0 and len(ys) > 0:
                    self.stress_strain_plot.add_trace(
                        xs, ys,
                        label=f"True ({'3-wave' if is_3w else '1-wave'})",
                        color="red", linewidth=2,
                        linestyle='--' if is_3w else '-',
                        alpha=0.7 if is_3w else 1.0,
                    )

            self.stress_strain_plot.enable_grid()
            self.stress_strain_plot.enable_legend()
            self.stress_strain_plot.refresh()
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
            self.velocity_plot.clear()
            time = results.get('time_windowed', results.get('time', []))
            if len(time) == 0:
                return

            for key, label, color, ls in [
                ('input_face_velocity', 'Input face', 'blue', '-'),
                ('output_face_velocity', 'Output face', 'red', '-'),
                ('deformation_velocity', 'Deformation', 'green', '--'),
            ]:
                y = results.get(key, [])
                if len(y) > 0:
                    plot_kwargs = dict(label=label, color=color, linewidth=1.5)
                    if ls == '--':
                        plot_kwargs['linestyle'] = '--'
                    if key == 'input_face_velocity':
                        self.velocity_plot.add_ontology_trace(
                            time[:len(y)], y,
                            x_series_type_uri='dyn:Time',
                            y_series_type_uri='dyn:InputFaceVelocity',
                            **plot_kwargs,
                        )
                    else:
                        self.velocity_plot.add_trace(
                            time[:len(y)], y, **plot_kwargs,
                        )

            self.velocity_plot.enable_grid()
            self.velocity_plot.enable_legend()
            self.velocity_plot.refresh()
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
            self.geometry_plot.clear()
            time = results.get('time_windowed', results.get('time', []))
            if len(time) == 0:
                return

            for key, label, color, ls in [
                ('instantaneous_length_1w', 'Length 1-wave', 'blue', '-'),
                ('instantaneous_length_3w', 'Length 3-wave', 'blue', '--'),
                ('instantaneous_area_1w', 'Area 1-wave', 'red', '-'),
                ('instantaneous_area_3w', 'Area 3-wave', 'red', '--'),
            ]:
                y = results.get(key, [])
                if len(y) > 0:
                    plot_kwargs = dict(
                        label=label, color=color,
                        linewidth=1.5, linestyle=ls,
                    )
                    if ls == '--':
                        plot_kwargs['alpha'] = 0.7
                    if key == 'instantaneous_length_1w':
                        self.geometry_plot.add_ontology_trace(
                            time[:len(y)], y,
                            x_series_type_uri='dyn:Time',
                            y_series_type_uri='dyn:InstantaneousLength',
                            **plot_kwargs,
                        )
                    else:
                        self.geometry_plot.add_trace(
                            time[:len(y)], y, **plot_kwargs,
                        )

            self.geometry_plot.enable_grid()
            self.geometry_plot.enable_legend()
            self.geometry_plot.refresh()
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
