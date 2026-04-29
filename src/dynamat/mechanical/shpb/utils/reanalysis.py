"""
SHPB Re-Analysis Utility

Provides SHPBReanalyzer class for re-running SHPB analysis when parameters change.
Supports two modes:
1. Analysis-only mode (fast): Re-run stress-strain calculation using existing aligned pulses
2. Full re-alignment mode: Re-run from raw data with updated alignment parameters

Example:
    >>> from dynamat.mechanical.shpb.utils import SHPBReanalyzer
    >>> from dynamat.ontology import OntologyManager
    >>>
    >>> manager = OntologyManager()
    >>> reanalyzer = SHPBReanalyzer(manager)
    >>>
    >>> # Load existing test
    >>> reanalyzer.load_test("path/to/test.ttl")
    >>>
    >>> # Update bar wave speed (e.g., after recalibration)
    >>> reanalyzer.update_bar_property('incident', 'wave_speed', 5000.0)
    >>>
    >>> # Re-run analysis
    >>> results = reanalyzer.recalculate(mode='analysis_only')
"""

from __future__ import annotations
import copy
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Literal

import numpy as np
import pandas as pd
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF

from dynamat.mechanical.shpb.core import (
    PulseDetector,
    PulseAligner,
    StressStrainCalculator,
)
from dynamat.mechanical.shpb.io import (
    SpecimenLoader,
)
from dynamat.ontology.query import extract_numeric_value
from dynamat.ontology.qudt import QUDTConverter  # direct unit conversions (e.g. unit:MicroSEC)
from dynamat.mechanical.shpb.io.series_config import get_series_metadata
from dynamat.mechanical.shpb.metrics import evaluate_all, MetricsResult
from dynamat.mechanical.shpb.metrics.bridge import metrics_result_to_form_data

logger = logging.getLogger(__name__)


class SHPBReanalyzer:
    """Re-analyze SHPB test data with updated parameters.

    Provides methods to load existing test data, update analysis parameters,
    and re-run calculations without modifying the original files.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Ontology manager instance for RDF queries.
    qudt_manager : QUDTManager, optional
        QUDT manager for unit conversions.

    Examples
    --------
    >>> reanalyzer = SHPBReanalyzer(ontology_manager)
    >>> reanalyzer.load_test("user_data/specimens/DYNML-A356-0001/DYNML_A356_0001_SHPBTest.ttl")
    >>> reanalyzer.update_bar_property('incident', 'wave_speed', 5000.0)
    >>> results = reanalyzer.recalculate(mode='analysis_only')
    >>> csv_path, ttl_path, validation = reanalyzer.save(version_suffix="_recalibrated")
    """

    # DynaMat ontology namespace
    DYN_NS = "https://dynamat.utep.edu/ontology#"

    def __init__(self, ontology_manager, qudt_manager=None):
        """Initialize the reanalyzer.

        Args:
            ontology_manager: OntologyManager instance for RDF queries
            qudt_manager: Optional QUDTManager for unit conversions
        """
        self.ontology_manager = ontology_manager
        self.qudt_manager = qudt_manager
        self.specimen_loader = SpecimenLoader(ontology_manager)

        # Data storage
        self._test_uri: Optional[str] = None
        self._test_ttl_path: Optional[Path] = None
        self._raw_csv_path: Optional[Path] = None
        self._processed_csv_path: Optional[Path] = None
        self._specimens_dir: Optional[Path] = None

        # Loaded data
        self._test_graph: Optional[Graph] = None
        self._raw_df: Optional[pd.DataFrame] = None
        self._processed_df: Optional[pd.DataFrame] = None
        self._aligned_pulses: Optional[Dict[str, np.ndarray]] = None

        # Parameters
        self._original_params: Dict[str, Any] = {}
        self._current_params: Dict[str, Any] = {}

        # Detection parameters for full re-alignment
        self._detection_params: Dict[str, Any] = {}
        self._alignment_params: Dict[str, Any] = {}

        # Results
        self._results: Optional[Dict[str, np.ndarray]] = None
        self._metrics_result: Optional[MetricsResult] = None

        # RDF serialization (InstanceWriter handles SHACL validation internally)
        # Lazy import to avoid circular: shpb → gui → ontology → shpb
        from dynamat.gui.parsers import InstanceWriter
        self._instance_writer = InstanceWriter(ontology_manager)

        logger.info("SHPBReanalyzer initialized")

    def load_test(
        self,
        test_uri_or_path: str,
        specimens_dir: Optional[Path] = None
    ) -> "SHPBReanalyzer":
        """Load an existing SHPB test for re-analysis.

        Args:
            test_uri_or_path: Test TTL file path or test URI
            specimens_dir: Base specimens directory (defaults to config.SPECIMENS_DIR)

        Returns:
            self for method chaining

        Raises:
            FileNotFoundError: If test file or data files not found
            ValueError: If test data is invalid
        """
        from dynamat.config import config

        # Resolve specimens directory
        if specimens_dir is None:
            specimens_dir = config.SPECIMENS_DIR
        self._specimens_dir = Path(specimens_dir)

        # Resolve test path
        test_path = Path(test_uri_or_path)
        if not test_path.is_absolute():
            test_path = self._specimens_dir / test_uri_or_path

        if not test_path.exists():
            raise FileNotFoundError(f"Test file not found: {test_path}")

        self._test_ttl_path = test_path
        logger.info(f"Loading test from: {test_path}")

        # Parse TTL file
        self._test_graph = Graph()
        self._test_graph.parse(test_path, format="turtle")

        # Extract test URI
        dyn = Namespace(self.DYN_NS)
        test_uris = list(self._test_graph.subjects(RDF.type, dyn.SHPBCompression))
        if not test_uris:
            raise ValueError(f"No SHPBCompression test found in {test_path}")
        self._test_uri = str(test_uris[0])
        logger.debug(f"Test URI: {self._test_uri}")

        # Load specimen files to get equipment properties
        self.specimen_loader.load_specimen_files(self._specimens_dir)

        # Extract file paths from TTL
        self._extract_file_paths()

        # Load CSV data
        self._load_csv_data()

        # Extract parameters from TTL and ontology
        self._extract_parameters()

        logger.info(f"Test loaded successfully: {self._test_uri}")
        return self

    def _extract_file_paths(self):
        """Extract raw and processed CSV file paths from TTL."""
        dyn = Namespace(self.DYN_NS)
        specimen_dir = self._test_ttl_path.parent

        # Query for raw file path
        raw_query = """
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?filePath WHERE {
            ?file a dyn:AnalysisFile ;
                  dyn:hasFilePath ?filePath .
            FILTER(CONTAINS(STR(?filePath), "raw"))
        }
        """
        raw_results = list(self._test_graph.query(raw_query))
        if raw_results:
            raw_rel_path = str(raw_results[0][0])
            self._raw_csv_path = specimen_dir / raw_rel_path
            logger.debug(f"Raw CSV path: {self._raw_csv_path}")

        # Query for processed file path
        proc_query = """
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?filePath WHERE {
            ?file a dyn:AnalysisFile ;
                  dyn:hasFilePath ?filePath .
            FILTER(CONTAINS(STR(?filePath), "processed"))
        }
        """
        proc_results = list(self._test_graph.query(proc_query))
        if proc_results:
            proc_rel_path = str(proc_results[0][0])
            self._processed_csv_path = specimen_dir / proc_rel_path
            logger.debug(f"Processed CSV path: {self._processed_csv_path}")

    def _load_csv_data(self):
        """Load raw and processed CSV data."""
        # Load processed CSV (contains aligned pulses)
        if self._processed_csv_path and self._processed_csv_path.exists():
            self._processed_df = pd.read_csv(self._processed_csv_path)
            logger.debug(f"Loaded processed CSV: {self._processed_df.shape}")

            # Extract aligned pulses
            self._aligned_pulses = {
                'time': self._processed_df['time'].values,
                'incident': self._processed_df['incident'].values,
                'transmitted': self._processed_df['transmitted'].values,
                'reflected': self._processed_df['reflected'].values,
            }
        else:
            logger.warning(f"Processed CSV not found: {self._processed_csv_path}")

        # Load raw CSV (for full re-alignment)
        if self._raw_csv_path and self._raw_csv_path.exists():
            self._raw_df = pd.read_csv(self._raw_csv_path)
            logger.debug(f"Loaded raw CSV: {self._raw_df.shape}")
        else:
            logger.warning(f"Raw CSV not found: {self._raw_csv_path}")

    def _extract_parameters(self):
        """Extract analysis parameters from TTL and ontology."""
        dyn = Namespace(self.DYN_NS)
        test_uri = URIRef(self._test_uri)

        # Extract equipment URIs from test
        equipment_query = """
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?strikerBar ?incidentBar ?transmissionBar
               ?incGauge ?trsGauge ?specimen WHERE {
            ?test dyn:hasStrikerBar ?strikerBar ;
                  dyn:hasIncidentBar ?incidentBar ;
                  dyn:hasTransmissionBar ?transmissionBar ;
                  dyn:hasIncidentStrainGauge ?incGauge ;
                  dyn:hasTransmissionStrainGauge ?trsGauge ;
                  dyn:performedOn ?specimen .
        }
        """
        equip_results = list(self._test_graph.query(equipment_query))
        if not equip_results:
            raise ValueError("Could not extract equipment URIs from test TTL")

        # Get first result
        result = equip_results[0]
        striker_uri = str(result[0])
        incident_bar_uri = str(result[1])
        transmission_bar_uri = str(result[2])
        incident_gauge_uri = str(result[3])
        transmission_gauge_uri = str(result[4])
        specimen_uri = str(result[5])

        # Get bar properties from ontology
        bar_props = ['hasOriginalLength', 'hasOriginalDiameter', 'hasOriginalCrossSection', 'hasMaterial']
        material_props = ['hasWaveSpeed', 'hasElasticModulus', 'hasDensity']

        def get_bar_with_material(bar_uri):
            """Get bar properties including material properties."""
            props = self.specimen_loader.get_multiple_properties(bar_uri, bar_props)
            material_uri = props.get('hasMaterial')
            if material_uri:
                mat_props = self.specimen_loader.get_multiple_properties(material_uri, material_props)
                props.update({
                    'wave_speed': mat_props.get('hasWaveSpeed'),
                    'elastic_modulus': mat_props.get('hasElasticModulus'),
                    'density': mat_props.get('hasDensity'),
                })
            return props

        striker_props = get_bar_with_material(striker_uri)
        incident_props = get_bar_with_material(incident_bar_uri)
        transmission_props = get_bar_with_material(transmission_bar_uri)

        # Get gauge properties (including distance for metrics)
        gauge_props = ['hasGaugeFactor', 'hasGaugeResistance',
                       'hasCalibrationVoltage', 'hasCalibrationResistance',
                       'hasDistanceFromSpecimen']
        inc_gauge_props = self.specimen_loader.get_multiple_properties(
            incident_gauge_uri, gauge_props)
        trs_gauge_props = self.specimen_loader.get_multiple_properties(
            transmission_gauge_uri, gauge_props)

        # Get specimen properties
        specimen_data = self.specimen_loader.get_specimen_data(specimen_uri)
        specimen_cross_section = extract_numeric_value(
            specimen_data['dimensions'].get('hasOriginalCrossSection'))
        specimen_height = extract_numeric_value(
            specimen_data['dimensions'].get('hasOriginalHeight'))
        specimen_diameter = extract_numeric_value(
            specimen_data['dimensions'].get('hasOriginalDiameter'))
        final_height = extract_numeric_value(
            specimen_data['dimensions'].get('hasFinalHeight'))
        final_diameter = extract_numeric_value(
            specimen_data['dimensions'].get('hasFinalDiameter'))

        # Get specimen material properties for metrics evaluation
        spec_mat_props = {}
        material_uri = specimen_data['material'].get('hasMaterial')
        if material_uri:
            spec_mat_props = self.specimen_loader.get_multiple_properties(
                material_uri,
                ['hasDensity', 'hasWaveSpeed', 'hasElasticModulus',
                 'hasPoissonsRatio', 'hasSpecificHeat',
                 'hasMaterialName', 'hasMaterialCode'])

        # Infer material class from material name
        material_class = self._infer_material_class(spec_mat_props)

        # Extract dimension uncertainties from QuantityValue BNodes
        height_unc = self._get_property_uncertainty(
            specimen_uri, 'hasOriginalHeight')
        diameter_unc = self._get_property_uncertainty(
            specimen_uri, 'hasOriginalDiameter')
        final_height_unc = self._get_property_uncertainty(
            specimen_uri, 'hasFinalHeight')
        final_diameter_unc = self._get_property_uncertainty(
            specimen_uri, 'hasFinalDiameter')

        # Build parameters dictionary
        self._original_params = {
            'striker_bar': {
                'uri': striker_uri,
                'length': striker_props.get('hasOriginalLength'),
                'diameter': striker_props.get('hasOriginalDiameter'),
                'cross_section': striker_props.get('hasOriginalCrossSection'),
                'wave_speed': striker_props.get('wave_speed'),
                'elastic_modulus': striker_props.get('elastic_modulus'),
                'density': striker_props.get('density'),
            },
            'incident_bar': {
                'uri': incident_bar_uri,
                'length': incident_props.get('hasOriginalLength'),
                'diameter': incident_props.get('hasOriginalDiameter'),
                'cross_section': incident_props.get('hasOriginalCrossSection'),
                'wave_speed': incident_props.get('wave_speed'),
                'elastic_modulus': incident_props.get('elastic_modulus'),
                'density': incident_props.get('density'),
            },
            'transmission_bar': {
                'uri': transmission_bar_uri,
                'length': transmission_props.get('hasOriginalLength'),
                'diameter': transmission_props.get('hasOriginalDiameter'),
                'cross_section': transmission_props.get('hasOriginalCrossSection'),
                'wave_speed': transmission_props.get('wave_speed'),
                'elastic_modulus': transmission_props.get('elastic_modulus'),
                'density': transmission_props.get('density'),
            },
            'specimen': {
                'uri': specimen_uri,
                'cross_section': specimen_cross_section,
                'height': specimen_height,
                'diameter': specimen_diameter,
                'final_height': final_height,
                'final_diameter': final_diameter,
                'height_unc': height_unc,
                'diameter_unc': diameter_unc,
                'final_height_unc': final_height_unc,
                'final_diameter_unc': final_diameter_unc,
                'density': spec_mat_props.get('hasDensity'),
                'wave_speed': spec_mat_props.get('hasWaveSpeed'),
                'elastic_modulus': spec_mat_props.get('hasElasticModulus'),
                'poissons_ratio': spec_mat_props.get('hasPoissonsRatio'),
                'specific_heat': spec_mat_props.get('hasSpecificHeat'),
                'material_class': material_class,
            },
            'incident_gauge': {
                'uri': incident_gauge_uri,
                'gauge_factor': inc_gauge_props.get('hasGaugeFactor'),
                'gauge_resistance': inc_gauge_props.get('hasGaugeResistance'),
                'calibration_voltage': inc_gauge_props.get('hasCalibrationVoltage'),
                'calibration_resistance': inc_gauge_props.get('hasCalibrationResistance'),
                'distance_from_specimen': inc_gauge_props.get('hasDistanceFromSpecimen'),
            },
            'transmission_gauge': {
                'uri': transmission_gauge_uri,
                'gauge_factor': trs_gauge_props.get('hasGaugeFactor'),
                'gauge_resistance': trs_gauge_props.get('hasGaugeResistance'),
                'calibration_voltage': trs_gauge_props.get('hasCalibrationVoltage'),
                'calibration_resistance': trs_gauge_props.get('hasCalibrationResistance'),
                'distance_from_specimen': trs_gauge_props.get('hasDistanceFromSpecimen'),
            },
            'test_conditions': {
                'striker_velocity': self._get_ttl_value('hasStrikerVelocity'),
            },
        }

        # Extract alignment parameters from TTL
        self._extract_alignment_params()

        # Extract detection parameters from TTL
        self._extract_detection_params()

        # Copy to current params
        self._current_params = copy.deepcopy(self._original_params)

        logger.debug(f"Parameters extracted: {list(self._original_params.keys())}")

    def _get_ttl_value(self, property_name: str) -> Optional[float]:
        """Get a property value from the test TTL.

        Handles both direct literal values and QuantityValue BNodes.
        """
        query = f"""
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        PREFIX qudt: <http://qudt.org/schema/qudt/>
        SELECT ?value WHERE {{
            ?test dyn:{property_name} ?raw .
            OPTIONAL {{ ?raw qudt:numericValue ?qvValue }}
            BIND(COALESCE(?qvValue, ?raw) AS ?value)
        }}
        """
        results = list(self._test_graph.query(query))
        if results:
            value = results[0][0]
            if hasattr(value, 'toPython'):
                return value.toPython()
            return float(value)
        return None

    @staticmethod
    def _infer_material_class(material_props: Dict[str, Any]) -> Optional[str]:
        """Infer material class from material name/code for metrics evaluation.

        Returns 'metal', 'polymer', 'ceramic', 'composite', or None.
        """
        for key in ['hasMaterialName', 'hasMaterialCode']:
            name = material_props.get(key, '')
            if name:
                name_lower = str(name).lower()
                if any(kw in name_lower for kw in
                       ['al', 'aluminum', 'aluminium', 'steel', 'ss',
                        'maraging', 'copper', 'cu', 'titanium', 'ti',
                        'iron', 'fe', 'nickel', 'ni', 'tungsten']):
                    return 'metal'
                if any(kw in name_lower for kw in
                       ['polymer', 'epoxy', 'nylon', 'peek', 'ptfe',
                        'polyethylene', 'polycarbonate']):
                    return 'polymer'
                if any(kw in name_lower for kw in
                       ['ceramic', 'alumina', 'zirconia', 'sic', 'si3n4']):
                    return 'ceramic'
                if any(kw in name_lower for kw in
                       ['composite', 'cfrp', 'gfrp', 'fiber']):
                    return 'composite'
        return None

    def _get_property_uncertainty(
        self, individual_uri: str, property_name: str
    ) -> Optional[float]:
        """Query qudt:standardUncertainty from a QuantityValue BNode.

        Args:
            individual_uri: Full URI of the individual (e.g., specimen URI)
            property_name: Local property name (e.g., 'hasOriginalHeight')

        Returns:
            Uncertainty as float, or None if not present.
        """
        DYN = self.DYN_NS
        query = f"""
        PREFIX dyn: <{DYN}>
        PREFIX qudt: <http://qudt.org/schema/qudt/>
        SELECT ?unc WHERE {{
            <{individual_uri}> dyn:{property_name} ?qv .
            ?qv qudt:standardUncertainty ?unc .
        }}
        """
        try:
            results = self.specimen_loader.sparql.execute_query(query)
            if results:
                value = results[0].get('unc')
                if value is not None:
                    if hasattr(value, 'toPython'):
                        value = value.toPython()
                    return float(value)
        except Exception as exc:
            logger.debug(f"Could not get uncertainty for {property_name}: {exc}")
        return None

    @staticmethod
    def _compute_relative_uncertainties(
        specimen: Dict[str, Any]
    ) -> Tuple[float, float]:
        """Compute relative uncertainties for stress and strain from dimension uncertainties.

        Mirrors the wizard's results_page.py logic:
            area_rel_unc   = 2 * (delta_d / d)   → delta_sigma/sigma
            height_rel_unc = delta_h / h          → delta_epsilon/epsilon

        Returns:
            (area_rel_unc, height_rel_unc) tuple of floats (0.0 if unavailable)
        """
        area_rel_unc = 0.0
        diameter = specimen.get('diameter')
        diameter_unc = specimen.get('diameter_unc')
        if diameter and diameter > 0 and diameter_unc and diameter_unc > 0:
            area_rel_unc = 2.0 * (diameter_unc / diameter)

        height_rel_unc = 0.0
        height = specimen.get('height')
        height_unc = specimen.get('height_unc')
        if height and height > 0 and height_unc and height_unc > 0:
            height_rel_unc = height_unc / height

        return area_rel_unc, height_rel_unc

    @staticmethod
    def _build_gauge_params_and_uncertainties(
        gauge: Dict[str, Any]
    ) -> Tuple[Optional[Dict], Optional[Dict]]:
        """Build gauge params dict and uncertainties dict from equipment gauge data.

        Args:
            gauge: Dict with keys like 'gauge_factor', 'gauge_resistance',
                   'calibration_voltage', 'calibration_resistance',
                   and optionally 'uncertainties' sub-dict.

        Returns:
            (gauge_params, gauge_uncertainties) tuple. Either may be None if
            required values are missing.
        """
        if not gauge or not gauge.get('gauge_factor'):
            return None, None

        gauge_params = {
            'gauge_res': gauge.get('gauge_resistance'),
            'gauge_factor': gauge.get('gauge_factor'),
            'cal_voltage': gauge.get('calibration_voltage'),
            'cal_resistance': gauge.get('calibration_resistance'),
        }

        gauge_uncertainties = gauge.get('uncertainties') or None

        return gauge_params, gauge_uncertainties

    def _extract_alignment_params(self):
        """Extract alignment parameters from TTL."""
        alignment_query = """
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?kLinear ?weightFBC ?weightCCC ?weightSRCV ?weightNRMSE
               ?tMin ?tMax ?rMin ?rMax ?shiftT ?shiftR ?nPoints WHERE {
            ?test dyn:hasAlignmentParams ?params .
            OPTIONAL { ?params dyn:hasKLinear ?kLinear }
            OPTIONAL { ?params dyn:hasFBCWeight ?weightFBC }
            OPTIONAL { ?params dyn:hasCCCWeight ?weightCCC }
            OPTIONAL { ?params dyn:hasSRCVWeight ?weightSRCV }
            OPTIONAL { ?params dyn:hasNRMSEWeight ?weightNRMSE }
            OPTIONAL { ?params dyn:hasTransmittedSearchMin ?tMin }
            OPTIONAL { ?params dyn:hasTransmittedSearchMax ?tMax }
            OPTIONAL { ?params dyn:hasReflectedSearchMin ?rMin }
            OPTIONAL { ?params dyn:hasReflectedSearchMax ?rMax }
            OPTIONAL { ?params dyn:hasTransmittedShiftValue ?shiftT }
            OPTIONAL { ?params dyn:hasReflectedShiftValue ?shiftR }
            OPTIONAL { ?params dyn:hasCenteredSegmentPoints ?nPoints }
        }
        """
        results = list(self._test_graph.query(alignment_query))
        if results:
            r = results[0]
            self._alignment_params = {
                'k_linear': float(r[0]) if r[0] else 0.35,
                'weight_fbc': float(r[1]) if r[1] else 0.35,
                'weight_ccc': float(r[2]) if r[2] else 0.25,
                'weight_srcv': float(r[3]) if r[3] else 0.25,
                'weight_nrmse': float(r[4]) if r[4] else 0.15,
                'search_bounds_t': (int(r[5]) if r[5] else None, int(r[6]) if r[6] else None),
                'search_bounds_r': (int(r[7]) if r[7] else None, int(r[8]) if r[8] else None),
                'shift_t': int(r[9]) if r[9] else None,
                'shift_r': int(r[10]) if r[10] else None,
                'n_points': int(r[11]) if r[11] else 25000,
            }
            logger.debug(f"Alignment params: {self._alignment_params}")

        # Extract thresh_ratio from SegmentationParams
        seg_query = """
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?thresh WHERE {
            ?test dyn:hasSegmentationParams ?seg .
            OPTIONAL { ?seg dyn:hasSegmentThreshold ?thresh }
        }
        """
        seg_results = list(self._test_graph.query(seg_query))
        if seg_results and seg_results[0][0]:
            self._alignment_params['thresh_ratio'] = float(seg_results[0][0])
        else:
            self._alignment_params.setdefault('thresh_ratio', 0.0)

    def _extract_detection_params(self):
        """Extract pulse detection parameters from TTL."""
        detection_query = """
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?type ?pulsePoints ?kTrials ?polarity ?minSep ?lb ?ub ?metric ?start ?end WHERE {
            ?detect a dyn:PulseDetectionParams ;
                    dyn:hasPulsePoints ?pulsePoints .
            OPTIONAL { ?detect dyn:hasKTrials ?kTrials }
            OPTIONAL { ?detect dyn:hasDetectionPolarity ?polarity }
            OPTIONAL { ?detect dyn:hasMinSeparation ?minSep }
            OPTIONAL { ?detect dyn:hasDetectionLowerBound ?lb }
            OPTIONAL { ?detect dyn:hasDetectionUpperBound ?ub }
            OPTIONAL { ?detect dyn:hasSelectionMetric ?metric }
            OPTIONAL { ?detect dyn:hasStartIndex ?start }
            OPTIONAL { ?detect dyn:hasEndIndex ?end }
            BIND(
                IF(CONTAINS(STR(?detect), "inc_detect"), "incident",
                IF(CONTAINS(STR(?detect), "trs_detect"), "transmitted",
                IF(CONTAINS(STR(?detect), "ref_detect"), "reflected", "unknown"))) AS ?type
            )
        }
        """
        results = list(self._test_graph.query(detection_query))
        for r in results:
            detect_type = str(r[0])
            if detect_type in ['incident', 'transmitted', 'reflected']:
                self._detection_params[detect_type] = {
                    'pulse_points': int(r[1]) if r[1] else None,
                    'k_trials': tuple(map(int, str(r[2]).split(','))) if r[2] else (5000, 2000, 1000),
                    'polarity': str(r[3]) if r[3] else 'compressive',
                    'min_separation': int(r[4]) if r[4] else None,
                    'lower_bound': int(r[5]) if r[5] else None,
                    'upper_bound': int(r[6]) if r[6] else None,
                    'metric': str(r[7]) if r[7] else 'median',
                    'window_start': int(r[8]) if r[8] else None,
                    'window_end': int(r[9]) if r[9] else None,
                }
        logger.debug(f"Detection params: {list(self._detection_params.keys())}")

    # ==================== Parameter Updates (Analysis) ====================

    def update_bar_property(
        self,
        bar_type: Literal['striker', 'incident', 'transmission'],
        property_name: str,
        new_value: float
    ) -> "SHPBReanalyzer":
        """Update a bar property for re-analysis.

        Args:
            bar_type: 'striker', 'incident', or 'transmission'
            property_name: 'wave_speed', 'elastic_modulus', 'cross_section', 'density'
            new_value: New value for the property

        Returns:
            self for method chaining
        """
        bar_key = f"{bar_type}_bar"
        if bar_key not in self._current_params:
            raise ValueError(f"Unknown bar type: {bar_type}")

        if property_name not in self._current_params[bar_key]:
            raise ValueError(f"Unknown property: {property_name}")

        old_value = self._current_params[bar_key][property_name]
        self._current_params[bar_key][property_name] = new_value
        logger.info(f"Updated {bar_key}.{property_name}: {old_value} -> {new_value}")
        return self

    def update_specimen_property(
        self,
        property_name: str,
        new_value: float
    ) -> "SHPBReanalyzer":
        """Update a specimen property for re-analysis.

        Args:
            property_name: 'cross_section' or 'height'
            new_value: New value for the property

        Returns:
            self for method chaining
        """
        if property_name not in self._current_params['specimen']:
            raise ValueError(f"Unknown specimen property: {property_name}")

        old_value = self._current_params['specimen'][property_name]
        self._current_params['specimen'][property_name] = new_value
        logger.info(f"Updated specimen.{property_name}: {old_value} -> {new_value}")
        return self

    def update_gauge_property(
        self,
        gauge_type: Literal['incident', 'transmission'],
        property_name: str,
        new_value: float
    ) -> "SHPBReanalyzer":
        """Update a strain gauge property for re-analysis.

        Args:
            gauge_type: 'incident' or 'transmission'
            property_name: 'gauge_factor', 'gauge_resistance', etc.
            new_value: New value for the property

        Returns:
            self for method chaining
        """
        gauge_key = f"{gauge_type}_gauge"
        if gauge_key not in self._current_params:
            raise ValueError(f"Unknown gauge type: {gauge_type}")

        if property_name not in self._current_params[gauge_key]:
            raise ValueError(f"Unknown gauge property: {property_name}")

        old_value = self._current_params[gauge_key][property_name]
        self._current_params[gauge_key][property_name] = new_value
        logger.info(f"Updated {gauge_key}.{property_name}: {old_value} -> {new_value}")
        return self

    def update_test_condition(
        self,
        property_name: str,
        new_value: float
    ) -> "SHPBReanalyzer":
        """Update a test condition for re-analysis.

        Args:
            property_name: 'striker_velocity'
            new_value: New value for the condition

        Returns:
            self for method chaining
        """
        if property_name not in self._current_params['test_conditions']:
            raise ValueError(f"Unknown test condition: {property_name}")

        old_value = self._current_params['test_conditions'][property_name]
        self._current_params['test_conditions'][property_name] = new_value
        logger.info(f"Updated test_conditions.{property_name}: {old_value} -> {new_value}")
        return self

    # ==================== Parameter Updates (Alignment) ====================

    def update_alignment_param(
        self,
        param_name: str,
        new_value
    ) -> "SHPBReanalyzer":
        """Update an alignment parameter for full re-alignment.

        Args:
            param_name: 'k_linear', 'search_bounds_t', 'search_bounds_r',
                       'weight_fbc', 'weight_ccc', 'weight_srcv', 'weight_nrmse'
            new_value: New value (tuple for bounds, float for others)

        Returns:
            self for method chaining
        """
        if param_name not in self._alignment_params:
            raise ValueError(f"Unknown alignment parameter: {param_name}")

        old_value = self._alignment_params[param_name]
        self._alignment_params[param_name] = new_value
        logger.info(f"Updated alignment.{param_name}: {old_value} -> {new_value}")
        return self

    # ==================== Inspection ====================

    def get_current_parameters(self) -> Dict[str, Any]:
        """Get the current analysis parameters.

        Returns:
            Dictionary of current parameters (may differ from original)
        """
        return copy.deepcopy(self._current_params)

    def get_original_parameters(self) -> Dict[str, Any]:
        """Get the original analysis parameters as loaded.

        Returns:
            Dictionary of original parameters
        """
        return copy.deepcopy(self._original_params)

    def get_parameter_changes(self) -> Dict[str, Tuple[Any, Any]]:
        """Get differences between original and current parameters.

        Returns:
            Dictionary mapping changed parameter paths to (original, current) tuples
        """
        changes = {}

        def compare_dict(orig, curr, path=""):
            for key in orig:
                current_path = f"{path}.{key}" if path else key
                if isinstance(orig[key], dict) and isinstance(curr.get(key), dict):
                    compare_dict(orig[key], curr[key], current_path)
                elif orig[key] != curr.get(key):
                    changes[current_path] = (orig[key], curr[key])

        compare_dict(self._original_params, self._current_params)
        return changes

    def get_alignment_parameters(self) -> Dict[str, Any]:
        """Get current alignment parameters.

        Returns:
            Dictionary of alignment parameters
        """
        return copy.deepcopy(self._alignment_params)

    # ==================== Execution ====================

    def recalculate(
        self,
        mode: Literal['analysis_only', 'full'] = 'analysis_only'
    ) -> Dict[str, np.ndarray]:
        """Re-run SHPB analysis with current parameters.

        Args:
            mode: 'analysis_only' uses existing aligned pulses (fast)
                  'full' re-runs alignment from raw data

        Returns:
            Dictionary with all calculated series (same format as StressStrainCalculator)
        """
        if mode == 'full':
            return self._recalculate_full()
        else:
            return self._recalculate_analysis_only()

    def _recalculate_analysis_only(self) -> Dict[str, np.ndarray]:
        """Re-run stress-strain calculation using existing aligned pulses."""
        if self._aligned_pulses is None:
            raise ValueError("No aligned pulses loaded. Use load_test() first.")

        logger.info("Running analysis-only recalculation...")

        # Get current parameters
        bar = self._current_params['incident_bar']
        specimen = self._current_params['specimen']
        inc_gauge = self._current_params.get('incident_gauge', {})
        trs_gauge = self._current_params.get('transmission_gauge', {})

        # Compute relative uncertainties from dimension uncertainties
        # delta_A/A = 2*(delta_d/d), delta_L/L = delta_h/h
        area_rel_unc, height_rel_unc = self._compute_relative_uncertainties(specimen)

        # Build gauge params and uncertainties for conversion uncertainty
        inc_gauge_params, inc_gauge_unc = self._build_gauge_params_and_uncertainties(inc_gauge)
        trs_gauge_params, trs_gauge_unc = self._build_gauge_params_and_uncertainties(trs_gauge)

        # Convert property-bound inputs to SI via the DomainQueries façade
        # (logs a one-shot warning per property missing dyn:hasUnit).
        to_si = self.ontology_manager.domain_queries.convert_property_to_si

        # Create calculator with SI inputs (m², m/s, Pa, m)
        calculator = StressStrainCalculator(
            bar_area=to_si(bar['cross_section'], 'dyn:hasOriginalCrossSection'),
            bar_wave_speed=to_si(bar['wave_speed'], 'dyn:hasWaveSpeed'),
            bar_elastic_modulus=to_si(bar['elastic_modulus'], 'dyn:hasElasticModulus'),
            specimen_area=to_si(specimen['cross_section'], 'dyn:hasOriginalCrossSection'),
            specimen_height=to_si(specimen['height'], 'dyn:hasOriginalHeight'),
            strain_scale_factor=1,  # Already processed in CSV
            use_voltage_input=False,  # CSV has strain values, not voltage
            specimen_area_rel_uncertainty=area_rel_unc,
            specimen_height_rel_uncertainty=height_rel_unc,
            incident_reflected_gauge_params=inc_gauge_params,
            transmitted_gauge_params=trs_gauge_params,
            incident_reflected_gauge_uncertainties=inc_gauge_unc,
            transmitted_gauge_uncertainties=trs_gauge_unc,
        )

        # Convert time to SI (seconds) for consistent integration —
        # direct unit conversion (unit:MicroSEC -> SI), no property lookup.
        converter = QUDTConverter(self.ontology_manager.qudt_manager)
        time_si = converter.array_to_si(
            self._aligned_pulses['time'], 'unit:MicroSEC'
        )

        # Run calculation (all outputs in SI: Pa, m, 1/s, N)
        results_si = calculator.calculate(
            incident=self._aligned_pulses['incident'],
            transmitted=self._aligned_pulses['transmitted'],
            reflected=self._aligned_pulses['reflected'],
            time_vector=time_si
        )

        # Convert SI results back to series metadata display units
        series_meta = get_series_metadata()
        self._results = {}
        for key, arr in results_si.items():
            meta = series_meta.get(key)
            if meta and meta.get('unit') and hasattr(arr, '__len__'):
                self._results[key] = converter.array_from_si(arr, meta['unit'])
            else:
                self._results[key] = arr

        # Compute full DQV contextual validity metrics
        self.compute_metrics()

        logger.info("Recalculation complete.")
        return self._results

    def _recalculate_full(self) -> Dict[str, np.ndarray]:
        """Re-run full analysis from raw data including alignment."""
        if self._raw_df is None:
            raise ValueError("No raw data loaded. Use load_test() first or "
                           "ensure raw CSV exists.")

        logger.info("Running full re-alignment and recalculation...")

        # Get current parameters
        bar = self._current_params['incident_bar']
        specimen = self._current_params['specimen']
        inc_gauge = self._current_params['incident_gauge']
        trs_gauge = self._current_params['transmission_gauge']

        # Get alignment parameters
        align = self._alignment_params
        n_pts = align.get('n_points', 25000)
        thresh_ratio = align.get('thresh_ratio', 0.0)

        # Get detection parameters
        inc_detect = self._detection_params.get('incident', {})
        trs_detect = self._detection_params.get('transmitted', {})
        ref_detect = self._detection_params.get('reflected', {})

        # Create detectors
        inc_detector = PulseDetector(
            pulse_points=inc_detect.get('pulse_points', 14768),
            k_trials=inc_detect.get('k_trials', (5000, 2000, 1000)),
            polarity=inc_detect.get('polarity', 'compressive'),
        )

        trs_detector = PulseDetector(
            pulse_points=trs_detect.get('pulse_points', 14768),
            k_trials=trs_detect.get('k_trials', (1500, 1000, 800)),
            polarity=trs_detect.get('polarity', 'compressive'),
        )

        ref_detector = PulseDetector(
            pulse_points=ref_detect.get('pulse_points', 14768),
            k_trials=ref_detect.get('k_trials', (1500, 1000, 500)),
            polarity='tensile',
        )

        # Detect windows
        logger.debug("Detecting pulse windows...")
        inc_window = inc_detector.find_window(
            self._raw_df['incident'].values,
            lower_bound=inc_detect.get('lower_bound'),
            upper_bound=inc_detect.get('upper_bound'),
            metric=inc_detect.get('metric', 'median'),
        )

        trs_window = trs_detector.find_window(
            self._raw_df['transmitted'].values,
            lower_bound=trs_detect.get('lower_bound'),
            upper_bound=trs_detect.get('upper_bound'),
            metric=trs_detect.get('metric', 'median'),
        )

        ref_window = ref_detector.find_window(
            self._raw_df['incident'].values,
            lower_bound=ref_detect.get('lower_bound'),
            upper_bound=ref_detect.get('upper_bound'),
            metric=ref_detect.get('metric', 'median'),
        )

        # Segment and center
        logger.debug("Segmenting and centering pulses...")
        inc_seg = inc_detector.segment_and_center(
            self._raw_df['incident'].values,
            inc_window,
            n_points=n_pts,
            polarity='compressive',
            thresh_ratio=thresh_ratio,
        )

        trs_seg = trs_detector.segment_and_center(
            self._raw_df['transmitted'].values,
            trs_window,
            n_points=n_pts,
            polarity='compressive',
            thresh_ratio=thresh_ratio,
        )

        ref_seg = ref_detector.segment_and_center(
            self._raw_df['incident'].values,
            ref_window,
            n_points=n_pts,
            polarity='tensile',
            thresh_ratio=thresh_ratio,
        )

        # Create time vector
        dt = np.median(np.diff(self._raw_df['time'].values))
        time_seg = np.arange(n_pts) * dt

        # Align pulses
        logger.debug("Running pulse alignment...")
        weights = {
            'fbc': align.get('weight_fbc', 0.35),
            'ccc': align.get('weight_ccc', 0.25),
            'srcv': align.get('weight_srcv', 0.25),
            'nrmse': align.get('weight_nrmse', 0.15),
        }

        aligner = PulseAligner(
            bar_wave_speed=bar['wave_speed'],
            specimen_height=specimen['height'],
            k_linear=align.get('k_linear', 0.35),
            weights=weights,
        )

        search_bounds_t = align.get('search_bounds_t')
        search_bounds_r = align.get('search_bounds_r')

        inc_aligned, trs_aligned, ref_aligned, shift_t, shift_r = aligner.align(
            incident=inc_seg,
            transmitted=trs_seg,
            reflected=ref_seg,
            time_vector=time_seg,
            search_bounds_t=search_bounds_t if all(search_bounds_t) else None,
            search_bounds_r=search_bounds_r if all(search_bounds_r) else None,
        )

        # Update alignment params with new shifts
        self._alignment_params['shift_t'] = shift_t
        self._alignment_params['shift_r'] = shift_r

        # Center time on rise front
        front_thresh = 0.08
        inc_abs = np.abs(inc_aligned)
        front_idx = np.argmax(inc_abs > front_thresh * inc_abs.max())
        time_aligned = (np.arange(n_pts) - front_idx) * dt

        # Update aligned pulses
        self._aligned_pulses = {
            'time': time_aligned,
            'incident': inc_aligned,
            'transmitted': trs_aligned,
            'reflected': ref_aligned,
        }

        logger.debug(f"Alignment complete. shift_t={shift_t}, shift_r={shift_r}")

        # Now run stress-strain calculation
        # Build gauge params for voltage conversion
        inc_gauge_params, inc_gauge_unc = self._build_gauge_params_and_uncertainties(inc_gauge)
        trs_gauge_params, trs_gauge_unc = self._build_gauge_params_and_uncertainties(trs_gauge)

        # Compute relative uncertainties from dimension uncertainties
        area_rel_unc, height_rel_unc = self._compute_relative_uncertainties(specimen)

        # Convert property-bound inputs to SI via the DomainQueries façade
        to_si = self.ontology_manager.domain_queries.convert_property_to_si

        calculator = StressStrainCalculator(
            bar_area=to_si(bar['cross_section'], 'dyn:hasOriginalCrossSection'),
            bar_wave_speed=to_si(bar['wave_speed'], 'dyn:hasWaveSpeed'),
            bar_elastic_modulus=to_si(bar['elastic_modulus'], 'dyn:hasElasticModulus'),
            specimen_area=to_si(specimen['cross_section'], 'dyn:hasOriginalCrossSection'),
            specimen_height=to_si(specimen['height'], 'dyn:hasOriginalHeight'),
            strain_scale_factor=1,
            use_voltage_input=True,
            incident_reflected_gauge_params=inc_gauge_params,
            transmitted_gauge_params=trs_gauge_params,
            specimen_area_rel_uncertainty=area_rel_unc,
            specimen_height_rel_uncertainty=height_rel_unc,
            incident_reflected_gauge_uncertainties=inc_gauge_unc,
            transmitted_gauge_uncertainties=trs_gauge_unc,
        )

        # Convert time to SI (seconds) — direct unit conversion.
        converter = QUDTConverter(self.ontology_manager.qudt_manager)
        time_si = converter.array_to_si(time_aligned, 'unit:MicroSEC')

        # Run calculation (all outputs in SI: Pa, m, 1/s, N)
        results_si = calculator.calculate(
            incident=inc_aligned,
            transmitted=trs_aligned,
            reflected=ref_aligned,
            time_vector=time_si
        )

        # Convert SI results back to series metadata display units
        series_meta = get_series_metadata()
        self._results = {}
        for key, arr in results_si.items():
            meta = series_meta.get(key)
            if meta and meta.get('unit') and hasattr(arr, '__len__'):
                self._results[key] = converter.array_from_si(arr, meta['unit'])
            else:
                self._results[key] = arr

        # Compute full DQV contextual validity metrics
        self.compute_metrics()

        logger.info("Full recalculation complete.")
        return self._results

    def get_results(self) -> Optional[Dict[str, np.ndarray]]:
        """Get the last calculated results.

        Returns:
            Results dictionary or None if not calculated
        """
        return self._results

    def get_metrics_result(self) -> Optional[MetricsResult]:
        """Get the full DQV contextual validity MetricsResult.

        Returns:
            MetricsResult or None if not computed
        """
        return self._metrics_result

    def compute_metrics(self) -> Optional[MetricsResult]:
        """Compute DQV contextual validity metrics for the current results.

        Calls evaluate_all() with all available parameters and stores the
        MetricsResult on self._metrics_result.

        Returns:
            MetricsResult or None if computation fails
        """
        if self._results is None or self._aligned_pulses is None:
            logger.warning("Cannot compute metrics: no results available")
            return None

        bar = self._current_params['incident_bar']
        striker = self._current_params['striker_bar']
        specimen = self._current_params['specimen']
        inc_gauge = self._current_params['incident_gauge']

        # Build raw_signals dict from raw CSV if available
        raw_signals = {}
        if self._raw_df is not None:
            for sig_type in ['incident', 'transmitted', 'reflected']:
                if sig_type in self._raw_df.columns:
                    raw_signals[sig_type] = self._raw_df[sig_type].values

        # Sampling interval
        time_col = self._aligned_pulses['time']
        sampling_interval = float(np.median(np.diff(time_col)))

        # Gauge-to-specimen distance and gauge-to-free-end
        gauge_to_specimen = inc_gauge.get('distance_from_specimen') or 0.0
        inc_bar_length = bar.get('length') or 0.0
        gauge_to_free_end = (
            (inc_bar_length - gauge_to_specimen)
            if inc_bar_length and gauge_to_specimen else None
        )

        # Pulse boundaries from detection params
        inc_detect = self._detection_params.get('incident', {})
        pulse_start_idx = inc_detect.get('window_start', 0) or 0
        pulse_end_idx = inc_detect.get('window_end', len(time_col) - 1) or (len(time_col) - 1)

        try:
            self._metrics_result = evaluate_all(
                # Stage 0-1: Raw signals
                raw_signals=raw_signals,
                time=time_col,
                sampling_interval=sampling_interval,
                # Stage 2: Geometry/setup
                specimen_length=specimen.get('height') or 0.0,
                specimen_diameter=specimen.get('diameter') or 0.0,
                specimen_density=specimen.get('density'),
                specimen_wave_speed=specimen.get('wave_speed'),
                specimen_elastic_modulus=specimen.get('elastic_modulus'),
                specimen_poissons_ratio=specimen.get('poissons_ratio'),
                specimen_specific_heat=specimen.get('specific_heat'),
                bar_diameter=bar.get('diameter') or 0.0,
                bar_wave_speed=bar.get('wave_speed') or 0.0,
                bar_elastic_modulus=bar.get('elastic_modulus') or 0.0,
                bar_density=bar.get('density') or 0.0,
                bar_area=bar.get('cross_section') or 0.0,
                specimen_area=specimen.get('cross_section') or 0.0,
                striker_length=striker.get('length') or 0.0,
                gauge_to_specimen=gauge_to_specimen,
                gauge_to_free_end=gauge_to_free_end,
                # Stage 3-6: Aligned pulses
                aligned_incident=self._aligned_pulses['incident'],
                aligned_reflected=self._aligned_pulses['reflected'],
                aligned_transmitted=self._aligned_pulses['transmitted'],
                # Stress-strain results
                stress_1w=self._results.get('stress_1w', np.array([])),
                stress_3w=self._results.get('stress_3w', np.array([])),
                strain_1w=self._results.get('strain_1w', np.array([])),
                strain_3w=self._results.get('strain_3w', np.array([])),
                strain_rate_1w=self._results.get('strain_rate_1w', np.array([])),
                strain_rate_3w=self._results.get('strain_rate_3w', np.array([])),
                bar_force_1w=self._results.get('bar_force_1w', np.array([])),
                bar_force_3w=self._results.get('bar_force_3w', np.array([])),
                # Pulse boundaries
                pulse_start_idx=pulse_start_idx,
                pulse_end_idx=pulse_end_idx,
                # Stage 7: Post-test dimensions
                final_length=specimen.get('final_height'),
                final_diameter=specimen.get('final_diameter'),
                # Material class for EAE range lookup
                material_class=specimen.get('material_class'),
                # Dimension uncertainties
                specimen_length_unc=specimen.get('height_unc'),
                specimen_diameter_unc=specimen.get('diameter_unc'),
                final_length_unc=specimen.get('final_height_unc'),
                final_diameter_unc=specimen.get('final_diameter_unc'),
                # Propagated relative uncertainties from StressStrainCalculator
                stress_rel_unc=self._results.get('relative_uncertainty_stress', 0.0) or 0.0,
                strain_rel_unc=self._results.get('relative_uncertainty_strain', 0.0) or 0.0,
            )
            logger.info(
                f"DQV metrics computed: {self._metrics_result.evaluation_stages_completed} "
                f"stages, critical_failure={self._metrics_result.critical_failure}"
            )
            return self._metrics_result
        except Exception as exc:
            logger.error(f"Failed to compute DQV metrics: {exc}", exc_info=True)
            self._metrics_result = None
            return None

    # ==================== Output ====================

    def save(
        self,
        version_suffix: str = "_reanalyzed",
        overwrite: bool = False
    ) -> Tuple[Path, Path, Any]:
        """Save re-analyzed results.

        Args:
            version_suffix: Suffix to add to filenames (ignored if overwrite=True)
            overwrite: If True, replace original files

        Returns:
            Tuple of (csv_path, ttl_path, validation_result).
        """
        if self._results is None:
            raise ValueError("No results to save. Run recalculate() first.")

        specimen_dir = self._test_ttl_path.parent
        test_name = self._test_ttl_path.stem

        # Determine output paths
        if overwrite:
            csv_path = self._processed_csv_path
            ttl_path = self._test_ttl_path
            logger.warning(f"Overwriting original files: {csv_path}, {ttl_path}")
        else:
            csv_path = specimen_dir / "processed" / f"{test_name}{version_suffix}_processed.csv"
            ttl_path = specimen_dir / f"{test_name}{version_suffix}.ttl"

        # Save processed CSV
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        results_df = pd.DataFrame(self._results)
        results_df.to_csv(csv_path, index=False, float_format='%.6f')
        logger.info(f"Saved processed CSV: {csv_path}")

        # Save TTL with updated parameters via InstanceWriter + SHACL
        validation_result = self._save_ttl(ttl_path, csv_path)
        logger.info(f"Saved TTL: {ttl_path} ({validation_result.get_summary()})")

        return csv_path, ttl_path, validation_result

    def _save_ttl(self, ttl_path: Path, csv_path: Path):
        """Save reanalysis TTL via InstanceWriter with SHACL validation.

        Strategy: start from the original test graph (which already passes
        SHACL for SHPBCompression), then overlay updated metrics and the
        ScienceTrustCard sub-instance.  This ensures all required fields
        (hasTestID, performedOn, equipment links, etc.) are present.

        SHACL validation is non-blocking — pre-existing violations in user
        data are logged but do not prevent saving the reanalysis overlay.

        Returns:
            ValidationResult from SHACL validation.
        """
        DYN = self.DYN_NS
        dyn = Namespace(DYN)

        test_id = (self._test_uri.split('#')[-1] if '#' in self._test_uri
                   else self._test_uri.rsplit('/', 1)[-1])
        test_local = self._test_uri.replace(DYN, 'dyn:')
        trust_card_id = f"{test_id}_trust_card"

        # --- Start from the original test graph ---
        graph = Graph()
        for triple in self._test_graph:
            graph.add(triple)

        test_ref = URIRef(self._test_uri)

        # --- Update processed CSV file path ---
        # Remove old processed file reference and add new one
        for s in list(graph.subjects(RDF.type, dyn.AnalysisFile)):
            for _, _, fp in graph.triples((s, dyn.hasFilePath, None)):
                if 'processed' in str(fp):
                    graph.remove((s, None, None))
                    break

        # Add new processed file reference
        processed_file_id = f"{test_id}_processed_csv"
        processed_file_ref = URIRef(f"{DYN}{processed_file_id}")
        from dynamat.gui.parsers import rdf_core
        ns = self._instance_writer.ns_manager
        graph.add((processed_file_ref, RDF.type, dyn.AnalysisFile))
        graph.add((processed_file_ref, dyn.hasFilePath,
                   rdf_core.convert_to_rdf_value(
                       csv_path.relative_to(self._test_ttl_path.parent).as_posix(),
                       ns)))
        graph.add((test_ref, dyn.hasAnalysisFile, processed_file_ref))

        # --- Update parameter changes ---
        changes = self.get_parameter_changes()
        if changes:
            changes_str = "; ".join(
                f"{k}: {v[0]} -> {v[1]}" for k, v in changes.items())
            graph.add((test_ref, dyn.hasParameterChanges,
                       rdf_core.convert_to_rdf_value(changes_str, ns)))

        # --- Update analysis timestamp ---
        from datetime import datetime
        graph.remove((test_ref, dyn.hasAnalysisTimestamp, None))
        graph.add((test_ref, dyn.hasAnalysisTimestamp,
                   rdf_core.convert_to_rdf_value(
                       datetime.now().isoformat(), ns)))

        # --- Remove legacy equilibrium metrics if present ---
        for old_eq in list(graph.objects(test_ref, dyn.hasEquilibriumMetrics)):
            graph.remove((old_eq, None, None))
            graph.remove((test_ref, dyn.hasEquilibriumMetrics, old_eq))

        # --- Build ScienceTrustCard via InstanceWriter + bridge ---
        if self._metrics_result is not None:
            # Remove old trust card if present
            for old_card in list(graph.objects(test_ref, dyn.hasScienceTrustCard)):
                # Remove card and all its BNode sub-triples
                self._remove_instance_tree(graph, old_card)
                graph.remove((test_ref, dyn.hasScienceTrustCard, old_card))

            trust_card_form_data = metrics_result_to_form_data(
                self._metrics_result, test_local)
            trust_card_instances = [
                (trust_card_form_data, 'dyn:ScienceTrustCard', trust_card_id),
            ]
            card_graph = self._instance_writer.create_instances_batch(
                trust_card_instances)

            # Merge trust card triples into main graph
            for triple in card_graph:
                graph.add(triple)

            # Link test to trust card
            trust_card_ref = URIRef(f"{DYN}{trust_card_id}")
            graph.add((test_ref, dyn.hasScienceTrustCard, trust_card_ref))

        # --- SHACL validation (non-blocking) ---
        # The graph is an overlay on the original test.  Pre-existing
        # violations in user data should not block re-analysis saves.
        validation_graph = rdf_core.build_validation_graph(
            graph, self._instance_writer.ontology.graph)
        validation_result = self._instance_writer.validator.validate(
            validation_graph)

        if validation_result.has_blocking_issues():
            logger.warning(
                f"SHACL validation: {len(validation_result.violations)} "
                f"violation(s) (non-blocking for reanalysis overlay)")
            for v in validation_result.violations:
                logger.warning(f"  SHACL violation: {v.get_display_message()}")

        if validation_result.warnings:
            for w in validation_result.warnings:
                logger.warning(f"SHACL warning: {w.get_display_message()}")

        # --- Save ---
        rdf_core.save_graph(graph, ttl_path)

        return validation_result

    @staticmethod
    def _remove_instance_tree(graph: Graph, node):
        """Remove a node and all BNode objects it references (recursive)."""
        from rdflib import BNode
        for _, _, obj in list(graph.triples((node, None, None))):
            if isinstance(obj, BNode):
                SHPBReanalyzer._remove_instance_tree(graph, obj)
        graph.remove((node, None, None))

    def __repr__(self) -> str:
        status = "loaded" if self._test_uri else "not loaded"
        return f"SHPBReanalyzer({status})"
