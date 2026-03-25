"""Results Page - Calculate and display stress-strain results.

Evaluates 29 contextual validity metrics across 8 stages after
stress-strain calculation, displaying a DQV-compliant Science Trust Card.
"""

import logging
import math
from typing import Optional, Dict

import numpy as np

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QGridLayout, QSplitter, QFrame,
    QTabWidget, QWidget, QScrollArea
)
from PyQt6.QtCore import Qt
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from .base_page import BaseSHPBPage
from .....mechanical.shpb.core.stress_strain import StressStrainCalculator
from .....ontology.query.quantity_helpers import extract_numeric_value, extract_uncertainty_value
from .....ontology.qudt import QUDTConverter, PropertyUnitResolver
from .....mechanical.shpb.io.series_config import (
    get_series_metadata, get_windowed_series_metadata, SHPB_DERIVATION_MAP
)
from ...base.plotting import create_plot_widget

logger = logging.getLogger(__name__)

DYN_NS = "https://dynamat.utep.edu/ontology#"

# Stage display names for Science Trust Card
STAGE_NAMES = {
    0: "Critical Pre-Check",
    1: "Signal Quality",
    2: "Pre-Conditions",
    3: "Equilibrium & Timing",
    4: "Science Window",
    5: "Conservation & Energy",
    6: "Global Sanity",
    7: "Post-Test Validation",
}

# Assessment string → display tier mapping
# Tier labels: Pass, Acceptable, Failed, Critical, Skipped
_ASSESSMENT_TIER = {
    # Pass — metric within optimal range
    'NoClipping': 'Pass',
    'PulsesSeparated': 'Pass',
    'Good': 'Pass',
    'GoodUtilization': 'Pass',
    'HighTrust': 'Pass',
    'Excellent': 'Pass',
    'NearOptimalGeometry': 'Pass',
    'WellMatched': 'Pass',
    'DispersionNegligible': 'Pass',
    'NoSecondaryReflectionRisk': 'Pass',
    'EquilibriumAchieved': 'Pass',
    'ElasticDataValid': 'Pass',
    'AdequateReverberations': 'Pass',
    'NegligibleInertia': 'Pass',
    'EnergyConserved': 'Pass',
    'MomentumConserved': 'Pass',
    'TestComplete': 'Pass',
    'NoDamageDetected': 'Pass',
    'InternallyConsistent': 'Pass',
    'GoodSNR': 'Pass',
    'NoResidual': 'Pass',
    'NegligibleThermalEffect': 'Pass',
    'VolumeConserved': 'Pass',
    'UniformDeformation': 'Pass',
    'AcceptableStrainAgreement': 'Pass',
    'ExpectedRange': 'Pass',
    'ContactMaintained': 'Pass',
    # Acceptable — not optimal but within tolerance
    'Acceptable': 'Acceptable',
    'AcceptableSNR': 'Acceptable',
    'LowUtilization': 'Acceptable',
    'ModerateInertia': 'Acceptable',
    'MinorResidualMotion': 'Acceptable',
    'Borderline': 'Acceptable',
    'YieldNearEquilibrium': 'Acceptable',
    'AcceptableConsistency': 'Acceptable',
    'AcceptableEnergyBalance': 'Acceptable',
    'AcceptableMomentumBalance': 'Acceptable',
    'ModerateThermalSoftening': 'Acceptable',
    'MinorNonUniformity': 'Acceptable',
    'DispersionCorrectionRecommended': 'Acceptable',
    'LatePulseContaminationRisk': 'Acceptable',
    'ModeratelyMismatched': 'Acceptable',
    'NoReferenceRange': 'Acceptable',
    'BriefSeparation': 'Acceptable',
    # Failed — outside acceptable range
    'Marginal': 'Failed',
    'Poor': 'Failed',
    'NearClipping': 'Failed',
    'VeryLowUtilization': 'Failed',
    'BaselineProblem': 'Failed',
    'DriftProblem': 'Failed',
    'FrictionRisk': 'Failed',
    'InertiaRisk': 'Failed',
    'HighlyMismatched': 'Failed',
    'SpecimenDominant': 'Failed',
    'DispersionCorrectionRequired': 'Failed',
    'SecondaryReflectionOverlap': 'Failed',
    'EquilibriumNotAchieved': 'Failed',
    'YieldBeforeEquilibrium': 'Failed',
    'InsufficientReverberations': 'Failed',
    'SignificantTrend': 'Failed',
    'SignificantNoise': 'Failed',
    'SignificantDisagreement': 'Failed',
    'SignificantInertia': 'Failed',
    'EnergyImbalance': 'Failed',
    'MomentumImbalance': 'Failed',
    'OutsideExpectedRange': 'Failed',
    'IncompleteDeformation': 'Failed',
    'SignificantResidualMotion': 'Failed',
    'InelasticOnsetDetected': 'Acceptable',
    'Inconsistent': 'Failed',
    'LowSNR': 'Failed',
    'TailTruncated': 'Failed',
    'SignificantThermalSoftening': 'Failed',
    'BarrelingDetected': 'Failed',
    'AnomalousContraction': 'Failed',
    'VolumeDeviation': 'Failed',
    'SignalOverestimates': 'Failed',
    'SignalUnderestimates': 'Failed',
    'VelocityMismatch': 'Failed',
    'LossOfContact': 'Failed',
    'Noisy': 'Failed',
    # Critical — Stage 0 failure, invalidates downstream analysis
    'CriticalFail': 'Critical',
    # Informational — report-only, no pass/fail judgement
    'Informational': 'Informational',
}

# Display tier → color
_TIER_COLORS = {
    'Pass': '#2e7d32',
    'Acceptable': '#f9a825',
    'Failed': '#c62828',
    'Critical': '#6a1b9a',
    'Skipped': '#757575',
    'Informational': '#1565c0',
}


def _display_tier(assessment: str) -> str:
    """Map assessment string to display tier label."""
    if not assessment or assessment == 'Skipped':
        return 'Skipped'
    return _ASSESSMENT_TIER.get(assessment, 'Failed')


def _tier_color(tier: str) -> str:
    """Map display tier to hex color."""
    return _TIER_COLORS.get(tier, '#c62828')


class ResultsPage(BaseSHPBPage):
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
        self._metric_tooltips: Dict[str, str] = self._load_metric_tooltips()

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
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Metrics and controls
        left_frame = QFrame()
        left_layout = QVBoxLayout(left_frame)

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

        char_labels = [
            ("Peak Stress (1-wave):", "peak_stress_1w"),
            ("Peak Strain (1-wave):", "peak_strain_1w"),
            ("Max Strain Rate:", "max_strain_rate"),
            ("Flow Stress:", "flow_stress"),
        ]

        self.char_labels = {}
        for row, (label, key) in enumerate(char_labels):
            chars_layout.addWidget(QLabel(label), row, 0)
            value_label = QLabel("--")
            self.char_labels[key] = value_label
            chars_layout.addWidget(value_label, row, 1)

        left_layout.addWidget(chars_group)

        splitter.addWidget(left_frame)

        # Right: Plots
        right_frame = QFrame()
        right_layout = QVBoxLayout(right_frame)

        self.plot_tabs = QTabWidget()

        # Stress-strain plot
        try:
            self.stress_strain_plot = create_plot_widget(
                self.ontology_manager,
                self.qudt_manager,
                show_toolbar=True
            )
            self.plot_tabs.addTab(self.stress_strain_plot, "Stress-Strain")
        except Exception as e:
            logger.warning(f"Could not create stress-strain plot: {e}")
            self.stress_strain_plot = None
            self.plot_tabs.addTab(QLabel("Plot unavailable"), "Stress-Strain")

        # Strain rate plot
        try:
            self.strain_rate_plot = create_plot_widget(
                self.ontology_manager,
                self.qudt_manager,
                show_toolbar=True
            )
            self.plot_tabs.addTab(self.strain_rate_plot, "Strain Rate")
        except Exception as e:
            logger.warning(f"Could not create strain rate plot: {e}")
            self.strain_rate_plot = None
            self.plot_tabs.addTab(QLabel("Plot unavailable"), "Strain Rate")

        # Stress vs time plot
        try:
            self.stress_time_plot = create_plot_widget(
                self.ontology_manager,
                self.qudt_manager,
                show_toolbar=True
            )
            self.plot_tabs.addTab(self.stress_time_plot, "Stress vs Time")
        except Exception as e:
            logger.warning(f"Could not create stress vs time plot: {e}")
            self.stress_time_plot = None
            self.plot_tabs.addTab(QLabel("Plot unavailable"), "Stress vs Time")

        # Strain vs time plot
        try:
            self.strain_time_plot = create_plot_widget(
                self.ontology_manager,
                self.qudt_manager,
                show_toolbar=True
            )
            self.plot_tabs.addTab(self.strain_time_plot, "Strain vs Time")
        except Exception as e:
            logger.warning(f"Could not create strain vs time plot: {e}")
            self.strain_time_plot = None
            self.plot_tabs.addTab(QLabel("Plot unavailable"), "Strain vs Time")

        # Bar displacement plot
        try:
            self.displacement_plot = create_plot_widget(
                self.ontology_manager,
                self.qudt_manager,
                show_toolbar=True
            )
            self.plot_tabs.addTab(self.displacement_plot, "Bar Displacement")
        except Exception as e:
            logger.warning(f"Could not create displacement plot: {e}")
            self.displacement_plot = None
            self.plot_tabs.addTab(QLabel("Plot unavailable"), "Bar Displacement")

        # Bar force plot
        try:
            self.force_plot = create_plot_widget(
                self.ontology_manager,
                self.qudt_manager,
                show_toolbar=True
            )
            self.plot_tabs.addTab(self.force_plot, "Bar Force")
        except Exception as e:
            logger.warning(f"Could not create force plot: {e}")
            self.force_plot = None
            self.plot_tabs.addTab(QLabel("Plot unavailable"), "Bar Force")

        right_layout.addWidget(self.plot_tabs)
        splitter.addWidget(right_frame)
        splitter.setSizes([350, 650])

        layout.addWidget(splitter)
        self._add_status_area()

    def initializePage(self) -> None:
        """Initialize page when it becomes current."""
        super().initializePage()

        # Clear stale visual state from any previous analysis run
        self._clear_display()

        # If results already calculated, show them
        if self.state.has_results():
            self._build_trust_card()
            self._update_plots()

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
                     self.displacement_plot, self.force_plot]:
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

    def _build_series_graph(self) -> Optional[Graph]:
        """Build RDF graph for windowed + processed DataSeries and AnalysisFile.

        Creates:
        - 1 processed AnalysisFile instance
        - 4 windowed DataSeries (time, incident, transmitted, reflected)
        - 16 processed DataSeries (8 x 1-wave + 8 x 3-wave)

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
            writer._setup_namespaces(g)

            test_id = (
                f"{self.state.specimen_id}_SHPBTest"
                if self.state.specimen_id
                else "_val"
            )

            results = self.state.calculation_results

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

            # ---- Windowed DataSeries (4 instances) ----
            windowed_meta = get_windowed_series_metadata()

            # Gauge URI mapping for windowed series
            inc_gauge = self.state.gauge_mapping.get('incident')
            tra_gauge = self.state.gauge_mapping.get('transmitted')
            gauge_for_windowed = {
                'incident_windowed': inc_gauge,
                'transmitted_windowed': tra_gauge,
                'reflected_windowed': inc_gauge,  # Reflected is on incident bar
            }

            proc_col_idx = 0  # Column index counter for processed CSV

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

                form_data[f"{DYN_NS}hasColumnIndex"] = proc_col_idx
                proc_col_idx += 1

                ref = writer.create_single_instance(
                    g, form_data, f"{DYN_NS}ProcessedData",
                    f"{test_id}_{series_name}"
                )
                g.add((ref, RDF.type, DYN.DataSeries))

                # Declare SeriesType individual
                st_ref = URIRef(meta['series_type'])
                g.add((st_ref, RDF.type, DYN.SeriesType))

                self.state.windowed_series_uris[series_name] = str(ref)

            # ---- Processed DataSeries (16 instances) ----
            series_meta = get_series_metadata()

            for col_name, data_array in results.items():
                # Skip raw columns - already handled
                if col_name in ('time', 'incident', 'transmitted', 'reflected'):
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
                if method:
                    sources = SHPB_DERIVATION_MAP.get(method, {}).get(base_name, [])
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

                form_data[f"{DYN_NS}hasColumnIndex"] = proc_col_idx
                proc_col_idx += 1

                ref = writer.create_single_instance(
                    g, form_data, f"{DYN_NS}ProcessedData",
                    f"{test_id}_{col_name}"
                )
                g.add((ref, RDF.type, DYN.DataSeries))

                # Attach relative uncertainty to stress/strain series
                UNC_KEY_MAP = {
                    'stress': 'relative_uncertainty_stress',
                    'true_stress': 'relative_uncertainty_true_stress',
                    'strain': 'relative_uncertainty_strain',
                    'true_strain': 'relative_uncertainty_true_strain',
                    'strain_rate': 'relative_uncertainty_strain_rate',
                    'true_strain_rate': 'relative_uncertainty_true_strain_rate',
                    'bar_displacement': 'relative_uncertainty_velocity',
                    'bar_force': 'relative_uncertainty_stress',
                    'input_face_velocity': 'relative_uncertainty_velocity',
                    'output_face_velocity': 'relative_uncertainty_velocity',
                    'deformation_velocity': 'relative_uncertainty_velocity',
                    'strain_energy_density': 'relative_uncertainty_sed',
                    'power_density': 'relative_uncertainty_power_density',
                    'work_hardening_rate': 'relative_uncertainty_whr',
                    'instantaneous_length': 'relative_uncertainty_length',
                    'instantaneous_area': 'relative_uncertainty_area',
                    'total_absorbed_energy': 'relative_uncertainty_total_energy',
                    'specific_energy_absorption': 'relative_uncertainty_sea',
                    'adiabatic_temp_rise': 'relative_uncertainty_temp_rise',
                }
                unc_result_key = UNC_KEY_MAP.get(base_name)
                if unc_result_key:
                    rel_unc = results.get(unc_result_key, 0.0)
                    if isinstance(rel_unc, (int, float)) and rel_unc > 0:
                        QUDT = Namespace("http://qudt.org/schema/qudt/")
                        g.add((ref, QUDT.relativeStandardUncertainty,
                               Literal(float(rel_unc), datatype=XSD.double)))

                # Declare SeriesType individual
                st_ref = URIRef(meta['series_type'])
                g.add((st_ref, RDF.type, DYN.SeriesType))

                self.state.processed_series_uris[col_name] = str(ref)

            self.logger.info(
                f"Built series graph: {len(self.state.windowed_series_uris)} windowed, "
                f"{len(self.state.processed_series_uris)} processed"
            )
            return g

        except Exception as e:
            self.logger.error(f"Failed to build series graph: {e}", exc_info=True)
            return None

    def _calculate_results(self) -> None:
        """Calculate stress-strain results."""
        self.show_progress()
        self.set_status("Calculating stress-strain curves...")

        try:
            # Get equipment properties
            equipment = self.state.equipment_properties
            if not equipment:
                raise ValueError("Equipment properties not available")

            # Get bar properties
            bar_area = extract_numeric_value(
                equipment.get('incident_bar', {}).get('cross_section'))
            bar_wave_speed = extract_numeric_value(
                equipment.get('incident_bar', {}).get('wave_speed'))
            bar_modulus = extract_numeric_value(
                equipment.get('incident_bar', {}).get('elastic_modulus'))

            if not all([bar_area, bar_wave_speed, bar_modulus]):
                raise ValueError("Missing bar properties")

            # Get specimen properties
            specimen_data = self.state.specimen_data or {}

            specimen_area = extract_numeric_value(
                specimen_data.get(f'{DYN_NS}hasOriginalCrossSection'))
            specimen_height = extract_numeric_value(
                specimen_data.get(f'{DYN_NS}hasOriginalHeight'))

            if not specimen_area or not specimen_height:
                raise ValueError("Missing specimen dimensions")

            # Extract absolute uncertainties directly from QV BNodes.
            # No propagation math here — the calculator handles everything.
            specimen_area_unc = extract_uncertainty_value(
                specimen_data.get(f'{DYN_NS}hasOriginalCrossSection')) or 0.0
            specimen_height_unc = extract_uncertainty_value(
                specimen_data.get(f'{DYN_NS}hasOriginalHeight')) or 0.0

            # Extract specimen material properties (density, specific heat)
            # for Tier-2 derived quantities (SEA, adiabatic temp rise)
            specimen_density = None
            specimen_density_unc = 0.0
            specimen_cp = None
            specimen_cp_unc = 0.0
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
                    unc = _loader.get_property_uncertainty(
                        material_uri, 'hasDensity')
                    if unc is not None:
                        specimen_density_unc = unc
                if specimen_cp is not None:
                    unc = _loader.get_property_uncertainty(
                        material_uri, 'hasSpecificHeat')
                    if unc is not None:
                        specimen_cp_unc = unc

            # Get aligned pulses
            incident = self.state.aligned_pulses.get('incident')
            transmitted = self.state.aligned_pulses.get('transmitted')
            reflected = self.state.aligned_pulses.get('reflected')
            time_vector = self.state.time_vector

            if incident is None or transmitted is None or reflected is None:
                raise ValueError("Aligned pulses not available")

            # Build gauge uncertainty dicts from equipment properties
            inc_gauge_unc = equipment.get('incident_gauge', {}).get('uncertainties')
            trs_gauge_unc = equipment.get('transmission_gauge', {}).get('uncertainties')

            # Build gauge params dicts (needed for uncertainty computation even without voltage input)
            inc_gauge = equipment.get('incident_gauge', {})
            trs_gauge = equipment.get('transmission_gauge', {})
            inc_gauge_params = {
                'gauge_factor': inc_gauge.get('gauge_factor'),
                'gauge_res': inc_gauge.get('gauge_resistance'),
                'cal_voltage': inc_gauge.get('calibration_voltage'),
                'cal_resistance': inc_gauge.get('calibration_resistance'),
            } if inc_gauge.get('gauge_factor') else None
            trs_gauge_params = {
                'gauge_factor': trs_gauge.get('gauge_factor'),
                'gauge_res': trs_gauge.get('gauge_resistance'),
                'cal_voltage': trs_gauge.get('calibration_voltage'),
                'cal_resistance': trs_gauge.get('calibration_resistance'),
            } if trs_gauge.get('gauge_factor') else None

            # Extract bar property uncertainties (absolute, from QV BNodes)
            inc_bar = equipment.get('incident_bar', {})
            bar_area_unc = inc_bar.get('cross_section_unc', 0.0)
            bar_modulus_unc = inc_bar.get('elastic_modulus_unc', 0.0)
            bar_wave_speed_unc = inc_bar.get('wave_speed_unc', 0.0)

            # Convert inputs to SI using ontology-defined property units
            converter = QUDTConverter(self.ontology_manager.qudt_manager)
            prop_resolver = PropertyUnitResolver(
                self.ontology_manager.graph, converter
            )
            to_si = prop_resolver.property_value_to_si

            # Convert density from stored unit (g/cm³) to SI (kg/m³) if present
            specimen_density_si = None
            specimen_density_unc_si = 0.0
            if specimen_density is not None:
                specimen_density_si = to_si(float(specimen_density), 'dyn:hasDensity')
                # Same conversion factor applies to the uncertainty
                if specimen_density_unc > 0:
                    specimen_density_unc_si = to_si(
                        float(specimen_density_unc), 'dyn:hasDensity')

            # Convert specific heat from stored unit to SI if present
            specimen_cp_si = None
            specimen_cp_unc_si = 0.0
            if specimen_cp is not None:
                specimen_cp_si = to_si(float(specimen_cp), 'dyn:hasSpecificHeat')
                if specimen_cp_unc > 0:
                    specimen_cp_unc_si = to_si(
                        float(specimen_cp_unc), 'dyn:hasSpecificHeat')

            # Create calculator with SI inputs (m², m/s, Pa, m)
            # All uncertainties are absolute (same unit as the value).
            self.calculator = StressStrainCalculator(
                bar_area=to_si(float(bar_area), 'dyn:hasCrossSection'),
                bar_wave_speed=to_si(float(bar_wave_speed), 'dyn:hasWaveSpeed'),
                bar_elastic_modulus=to_si(float(bar_modulus), 'dyn:hasElasticModulus'),
                specimen_area=to_si(float(specimen_area), 'dyn:hasOriginalCrossSection'),
                specimen_height=to_si(float(specimen_height), 'dyn:hasOriginalHeight'),
                strain_scale_factor=1.0,
                use_voltage_input=True,
                incident_reflected_gauge_params=inc_gauge_params,
                transmitted_gauge_params=trs_gauge_params,
                incident_reflected_gauge_uncertainties=inc_gauge_unc,
                transmitted_gauge_uncertainties=trs_gauge_unc,
                bar_area_uncertainty=to_si(float(bar_area_unc), 'dyn:hasCrossSection') if bar_area_unc else 0.0,
                bar_elastic_modulus_uncertainty=to_si(float(bar_modulus_unc), 'dyn:hasElasticModulus') if bar_modulus_unc else 0.0,
                bar_wave_speed_uncertainty=to_si(float(bar_wave_speed_unc), 'dyn:hasWaveSpeed') if bar_wave_speed_unc else 0.0,
                specimen_area_uncertainty=to_si(float(specimen_area_unc), 'dyn:hasOriginalCrossSection') if specimen_area_unc else 0.0,
                specimen_height_uncertainty=to_si(float(specimen_height_unc), 'dyn:hasOriginalHeight') if specimen_height_unc else 0.0,
                specimen_density=specimen_density_si,
                specimen_specific_heat=specimen_cp_si,
                specimen_density_uncertainty=specimen_density_unc_si,
                specimen_specific_heat_uncertainty=specimen_cp_unc_si,
            )

            # Convert time vector to SI (seconds) for consistent integration
            time_vector_si = converter.array_to_si(time_vector, 'unit:MicroSEC')

            # Calculate results (all outputs in SI: Pa, m, 1/s, N)
            results_si = self.calculator.calculate(
                incident,
                transmitted,
                reflected,
                time_vector_si
            )

            # Convert SI results back to series metadata display units
            # so downstream consumers (plots, CSV, labels) see familiar units
            series_meta = get_series_metadata()
            results = {}
            for key, arr in results_si.items():
                meta = series_meta.get(key)
                if meta and meta.get('unit') and hasattr(arr, '__len__'):
                    results[key] = converter.array_from_si(arr, meta['unit'])
                else:
                    results[key] = arr  # scalars (uncertainties) pass through

            # Store results (flat dict for backward compat)
            self.state.calculation_results = results

            # Evaluate contextual validity metrics (29 metrics, 8 stages)
            self.set_status("Evaluating contextual validity metrics...")

            from .....mechanical.shpb.metrics import evaluate_all
            from .....mechanical.shpb.metrics.bridge import (
                extract_metrics_inputs, metrics_result_to_form_data
            )

            inputs = extract_metrics_inputs(self.state, self.ontology_manager)
            metrics_result = evaluate_all(**inputs)
            self.state.metrics_result = metrics_result

            # Convert to DQV form data for InstanceWriter serialization
            # Clean hyphens→underscores to match InstanceWriter._create_instance_uri()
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
            self.logger.info(
                f"Stress-strain calculation completed. "
                f"Metrics: {len(metrics_result.metrics)} evaluated, "
                f"stages={metrics_result.evaluation_stages_completed}, "
                f"critical_failure={metrics_result.critical_failure}"
            )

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
            stage_name = STAGE_NAMES.get(stage_num, f"Stage {stage_num}")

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
                    val_text = f"{metric.value:.4f}"
                    if metric.uncertainty is not None:
                        val_text += f" \u00b1 {metric.uncertainty:.4f}"
                else:
                    val_text = str(metric.value)

                val_label = QLabel(val_text)
                grid.addWidget(val_label, row, 1)

                # Assessment tier badge
                assessment = metric.assessment if not metric.skipped else "Skipped"
                tier = _display_tier(assessment)
                color = _tier_color(tier)
                badge = QLabel(tier)
                badge.setStyleSheet(
                    f"color: {color}; font-weight: bold; padding: 1px 4px;"
                )
                badge.setToolTip(assessment)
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

    def _update_plots(self) -> None:
        """Update plots with results."""
        results = self.state.calculation_results
        if not results:
            return

        self._update_stress_strain_plot(results)
        self._update_strain_rate_plot(results)
        self._update_stress_time_plot(results)
        self._update_strain_time_plot(results)
        self._update_displacement_plot(results)
        self._update_force_plot(results)

    def _update_stress_strain_plot(self, results: Dict) -> None:
        """Update stress-strain plot with engineering and true curves."""
        if not self.stress_strain_plot:
            return

        try:
            self.stress_strain_plot.clear()

            # Engineering 1-wave (solid blue)
            strain_1w = results.get('strain_1w', [])
            stress_1w = results.get('stress_1w', [])
            if len(strain_1w) > 0 and len(stress_1w) > 0:
                self.stress_strain_plot.add_ontology_trace(
                    strain_1w, stress_1w,
                    x_series_type_uri='dyn:Strain',
                    y_series_type_uri='dyn:Stress',
                    label="1-wave", color="blue", linewidth=2
                )

                # Uncertainty band for 1-wave stress-strain
                rel_unc = results.get('relative_uncertainty_stress', 0.0)
                if rel_unc > 0:
                    self.stress_strain_plot.fill_between(
                        strain_1w,
                        stress_1w * (1 - rel_unc),
                        stress_1w * (1 + rel_unc),
                        color='blue', alpha=0.12,
                        label=f'\u00b1{rel_unc:.2%} systematic'
                    )

            # Engineering 3-wave (dashed blue)
            strain_3w = results.get('strain_3w', [])
            stress_3w = results.get('stress_3w', [])
            if len(strain_3w) > 0 and len(stress_3w) > 0:
                self.stress_strain_plot.add_trace(
                    strain_3w, stress_3w,
                    label="3-wave", color="blue",
                    linestyle='--', linewidth=2, alpha=0.7
                )

            # True 1-wave (solid red)
            true_strain_1w = results.get('true_strain_1w', [])
            true_stress_1w = results.get('true_stress_1w', [])
            if len(true_strain_1w) > 0 and len(true_stress_1w) > 0:
                self.stress_strain_plot.add_trace(
                    true_strain_1w, true_stress_1w,
                    label="True (1-wave)", color="red", linewidth=2
                )

            # True 3-wave (dashed red)
            true_strain_3w = results.get('true_strain_3w', [])
            true_stress_3w = results.get('true_stress_3w', [])
            if len(true_strain_3w) > 0 and len(true_stress_3w) > 0:
                self.stress_strain_plot.add_trace(
                    true_strain_3w, true_stress_3w,
                    label="True (3-wave)", color="red",
                    linestyle='--', linewidth=2, alpha=0.7
                )

            self.stress_strain_plot.enable_grid()
            self.stress_strain_plot.enable_legend()
            self.stress_strain_plot.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update stress-strain plot: {e}")

    def _update_strain_rate_plot(self, results: Dict) -> None:
        """Update strain rate vs time plot."""
        if not self.strain_rate_plot:
            return

        try:
            self.strain_rate_plot.clear()

            time = results.get('time', [])
            if len(time) == 0:
                return

            # Engineering 1-wave (solid blue)
            sr_1w = results.get('strain_rate_1w', [])
            if len(sr_1w) > 0:
                self.strain_rate_plot.add_ontology_trace(
                    time[:len(sr_1w)], sr_1w,
                    x_series_type_uri='dyn:Time',
                    y_series_type_uri='dyn:StrainRate',
                    label="1-wave", color="blue", linewidth=1.5
                )

            # Engineering 3-wave (dashed blue)
            sr_3w = results.get('strain_rate_3w', [])
            if len(sr_3w) > 0:
                self.strain_rate_plot.add_trace(
                    time[:len(sr_3w)], sr_3w,
                    label="3-wave", color="blue",
                    linestyle='--', linewidth=2, alpha=0.7
                )

            # True 1-wave (solid red)
            true_sr_1w = results.get('true_strain_rate_1w', [])
            if len(true_sr_1w) > 0:
                self.strain_rate_plot.add_trace(
                    time[:len(true_sr_1w)], true_sr_1w,
                    label="True 1-wave", color="red", linewidth=1.5
                )

            # True 3-wave (dashed red)
            true_sr_3w = results.get('true_strain_rate_3w', [])
            if len(true_sr_3w) > 0:
                self.strain_rate_plot.add_trace(
                    time[:len(true_sr_3w)], true_sr_3w,
                    label="True 3-wave", color="red",
                    linestyle='--', linewidth=2, alpha=0.7
                )

            self.strain_rate_plot.enable_grid()
            self.strain_rate_plot.enable_legend()
            self.strain_rate_plot.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update strain rate plot: {e}")

    def _update_stress_time_plot(self, results: Dict) -> None:
        """Update stress vs time plot."""
        if not self.stress_time_plot:
            return

        try:
            self.stress_time_plot.clear()

            time = results.get('time', [])
            if len(time) == 0:
                return

            # Engineering 1-wave (solid blue)
            stress_1w = results.get('stress_1w', [])
            if len(stress_1w) > 0:
                self.stress_time_plot.add_ontology_trace(
                    time[:len(stress_1w)], stress_1w,
                    x_series_type_uri='dyn:Time',
                    y_series_type_uri='dyn:Stress',
                    label="1-wave", color="blue", linewidth=1.5
                )

                # Uncertainty band for 1-wave stress vs time
                rel_unc = results.get('relative_uncertainty_stress', 0.0)
                if rel_unc > 0:
                    self.stress_time_plot.fill_between(
                        time[:len(stress_1w)],
                        stress_1w * (1 - rel_unc),
                        stress_1w * (1 + rel_unc),
                        color='blue', alpha=0.12,
                        label=f'\u00b1{rel_unc:.2%} area unc.'
                    )

            # Engineering 3-wave (dashed blue)
            stress_3w = results.get('stress_3w', [])
            if len(stress_3w) > 0:
                self.stress_time_plot.add_trace(
                    time[:len(stress_3w)], stress_3w,
                    label="3-wave", color="blue",
                    linestyle='--', linewidth=1.5, alpha=0.7
                )

            # True 1-wave (solid red)
            true_stress_1w = results.get('true_stress_1w', [])
            if len(true_stress_1w) > 0:
                self.stress_time_plot.add_trace(
                    time[:len(true_stress_1w)], true_stress_1w,
                    label="True 1-wave", color="red", linewidth=1.5
                )

            # True 3-wave (dashed red)
            true_stress_3w = results.get('true_stress_3w', [])
            if len(true_stress_3w) > 0:
                self.stress_time_plot.add_trace(
                    time[:len(true_stress_3w)], true_stress_3w,
                    label="True 3-wave", color="red",
                    linestyle='--', linewidth=1.5, alpha=0.7
                )

            self.stress_time_plot.enable_grid()
            self.stress_time_plot.enable_legend()
            self.stress_time_plot.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update stress vs time plot: {e}")

    def _update_strain_time_plot(self, results: Dict) -> None:
        """Update strain vs time plot with engineering and true curves."""
        if not self.strain_time_plot:
            return

        try:
            self.strain_time_plot.clear()

            time = results.get('time', [])
            if len(time) == 0:
                return

            # Engineering 1-wave (solid blue)
            strain_1w = results.get('strain_1w', [])
            if len(strain_1w) > 0:
                self.strain_time_plot.add_ontology_trace(
                    time[:len(strain_1w)], strain_1w,
                    x_series_type_uri='dyn:Time',
                    y_series_type_uri='dyn:Strain',
                    label="1-wave", color="blue", linewidth=1.5
                )

                # Uncertainty band for 1-wave strain vs time
                rel_unc = results.get('relative_uncertainty_strain', 0.0)
                if rel_unc > 0:
                    self.strain_time_plot.fill_between(
                        time[:len(strain_1w)],
                        strain_1w * (1 - rel_unc),
                        strain_1w * (1 + rel_unc),
                        color='green', alpha=0.12,
                        label=f'\u00b1{rel_unc:.2%} height unc.'
                    )

            # Engineering 3-wave (dashed blue)
            strain_3w = results.get('strain_3w', [])
            if len(strain_3w) > 0:
                self.strain_time_plot.add_trace(
                    time[:len(strain_3w)], strain_3w,
                    label="3-wave", color="blue",
                    linestyle='--', linewidth=1.5, alpha=0.7
                )

            # True 1-wave (solid red)
            true_strain_1w = results.get('true_strain_1w', [])
            if len(true_strain_1w) > 0:
                self.strain_time_plot.add_trace(
                    time[:len(true_strain_1w)], true_strain_1w,
                    label="True 1-wave", color="red", linewidth=1.5
                )

            # True 3-wave (dashed red)
            true_strain_3w = results.get('true_strain_3w', [])
            if len(true_strain_3w) > 0:
                self.strain_time_plot.add_trace(
                    time[:len(true_strain_3w)], true_strain_3w,
                    label="True 3-wave", color="red",
                    linestyle='--', linewidth=1.5, alpha=0.7
                )

            self.strain_time_plot.enable_grid()
            self.strain_time_plot.enable_legend()
            self.strain_time_plot.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update strain vs time plot: {e}")

    def _update_displacement_plot(self, results: Dict) -> None:
        """Update bar displacement vs time plot."""
        if not self.displacement_plot:
            return

        try:
            self.displacement_plot.clear()

            time = results.get('time', [])
            if len(time) == 0:
                return

            # 1-wave (solid blue)
            disp_1w = results.get('bar_displacement_1w', [])
            if len(disp_1w) > 0:
                self.displacement_plot.add_ontology_trace(
                    time[:len(disp_1w)], disp_1w,
                    x_series_type_uri='dyn:Time',
                    y_series_type_uri='dyn:BarDisplacement',
                    label="1-wave", color="blue", linewidth=1.5
                )

            # 3-wave (dashed blue)
            disp_3w = results.get('bar_displacement_3w', [])
            if len(disp_3w) > 0:
                self.displacement_plot.add_trace(
                    time[:len(disp_3w)], disp_3w,
                    label="3-wave", color="blue",
                    linestyle='--', linewidth=1.5, alpha=0.7
                )

            self.displacement_plot.enable_grid()
            self.displacement_plot.enable_legend()
            self.displacement_plot.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update displacement plot: {e}")

    def _update_force_plot(self, results: Dict) -> None:
        """Update bar force vs time plot."""
        if not self.force_plot:
            return

        try:
            self.force_plot.clear()

            time = results.get('time', [])
            if len(time) == 0:
                return

            # 1-wave (solid blue)
            force_1w = results.get('bar_force_1w', [])
            if len(force_1w) > 0:
                self.force_plot.add_ontology_trace(
                    time[:len(force_1w)], force_1w,
                    x_series_type_uri='dyn:Time',
                    y_series_type_uri='dyn:BarForce',
                    label="1-wave", color="blue", linewidth=1.5
                )

            # 3-wave (dashed blue)
            force_3w = results.get('bar_force_3w', [])
            if len(force_3w) > 0:
                self.force_plot.add_trace(
                    time[:len(force_3w)], force_3w,
                    label="3-wave", color="blue",
                    linestyle='--', linewidth=1.5, alpha=0.7
                )

            self.force_plot.enable_grid()
            self.force_plot.enable_legend()
            self.force_plot.refresh()

        except Exception as e:
            self.logger.error(f"Failed to update force plot: {e}")
