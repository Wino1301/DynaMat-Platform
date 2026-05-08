"""
Shared state dataclass for the SHPB analysis wizard.

Role
----
Holds every intermediate value the wizard pages produce, organised
per analysis stage. Metadata travels as ontology form-data dicts
(``{property_uri: value}``) for each ``dyn:`` class the pipeline
touches; runtime arrays (``pandas.DataFrame``, ``numpy.ndarray``)
stay as typed fields. Pages read / write via accessor helpers
(``get_equipment_value``, ``get_detection_param``, …) so callers
never need to know the URI prefix.

The per-stage form-data dicts are conceptually the URI-keyed ``_slots``
design from Phase 0, federated across stages instead of consolidated.
Phase 5d will refactor this class to inherit from
:class:`AnalysisStateBase` so the consolidated ``_slots`` accessors
are available alongside; existing fields are preserved during the
transition so pages keep working.

Ontology Terms
--------------
- ``dyn:Specimen`` — selected on stage 1; URI stored in
  :attr:`specimen_uri`
- ``dyn:SHPBCompression`` — equipment form data target class
- ``dyn:PulseDetectionParams`` — three instances per non-elastic test
  (incident / transmitted / reflected)
- ``dyn:SegmentationParams`` / ``dyn:AlignmentParams`` — single
  instance each
- ``dyn:ScienceTrustCard`` + ``dqv:QualityMeasurement`` — populated
  by the results page

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared.analysis_state` — Phase
  0 :class:`AnalysisStateBase` (future inheritance target)
- :mod:`dynamat.gui.widgets.analysis.shpb.shpb_analysis_wizard` —
  owns the singleton instance
- :mod:`dynamat.gui.widgets.analysis.shpb.state.test_ttl_loader` —
  rebuilds an :class:`SHPBAnalysisState` from an existing TTL for
  re-analysis
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ...shared.analysis_state import AnalysisStateBase
from ..constants import DYN_NS

# Pathway-shape URI for an SHPB material test. The elastic pathway
# uses the same target shape (dyn:SHPBCompression) — the difference
# is in the SPARQL conditional ReflectedDetectionRequiredConstraint
# and the absence of dyn:performedOn, both expressed at the data
# level rather than via a separate shape.
_SHPB_PATHWAY_SHAPE = "dyn:SHPBCompressionShape"


@dataclass
class SHPBAnalysisState(AnalysisStateBase):
    """
    Wizard-shared state, federated by analysis stage.

    Inherits from :class:`AnalysisStateBase`, which adds the URI-keyed
    ``_slots`` dict + accessors (``get`` / ``set`` / ``has`` / ``clear``
    / ``missing``) and the ``pathway_shape`` field. Existing federated
    per-stage fields (``equipment_form_data``, ``detection_form_data``,
    …) are preserved unchanged so existing pages continue to work via
    their accessor helpers; new code (Phase 5e onwards) can use the
    inherited ``_slots`` API directly.

    Populated progressively as the user advances through the wizard;
    every field defaults to ``None`` or an empty container so partial
    states are valid mid-workflow. Pages read / write via accessor
    helpers (``get_equipment_value``, ``get_detection_param``, …) so
    the URI prefix stays hidden from callers.

    Phase 5d landed the inheritance; field consolidation onto
    ``_slots`` (so the federated dicts disappear) is left for the
    larger Phase 5e/5f refactors that touch the heavy results/export
    pages.

    Attributes
    ----------
    pathway_shape : str or None
        Inherited from :class:`AnalysisStateBase`. Auto-set to
        ``"dyn:SHPBCompressionShape"`` on creation; both elastic and
        material SHPB runs target the same shape.
    _slots : dict
        Inherited from :class:`AnalysisStateBase`. Empty by default;
        populated as Phase 5e/5f wire individual values into it.
    is_elastic : bool
        Pathway flag (``True`` = bar-on-bar elastic calibration). Will
        eventually be derivable from ``pathway_shape`` once the
        ``shared/`` foundation supports per-pathway shape variants;
        kept as a top-level field for now to avoid churning every
        consumer in this sub-phase.
    """

    # ==================== TEST MODE ====================
    is_elastic: bool = False  # True for elastic bar-to-bar calibration tests

    # ==================== SPECIMEN (from EntitySelectorWidget) ====================
    specimen_uri: Optional[str] = None
    specimen_id: Optional[str] = None
    specimen_data: Optional[Dict[str, Any]] = None  # Full specimen properties

    # ==================== RAW DATA (from RawDataLoaderWidget) ====================
    raw_df: Optional[pd.DataFrame] = None
    csv_file_path: Optional[Path] = None
    csv_separator: str = ","
    column_mapping: Dict[str, str] = field(default_factory=dict)
    unit_mapping: Dict[str, Dict[str, str]] = field(default_factory=dict)
    sampling_interval: Optional[float] = None  # microseconds (μs)
    total_samples: Optional[int] = None
    # Auto-computed file metadata (property_uri -> value)
    raw_file_metadata: Optional[Dict[str, Any]] = None
    # Strain gauge URIs per signal  {'incident': uri, 'transmitted': uri}
    gauge_mapping: Dict[str, Optional[str]] = field(default_factory=dict)
    # DAQ channel config per signal  {'incident': {adc_full_scale, adc_bits, trigger_threshold}, ...}
    daq_config: Optional[Dict[str, Dict[str, Any]]] = None
    # Series URI tracking for cross-page linking (populated by page graph builders)
    # e.g. {'time': 'dyn:..._time', 'incident': 'dyn:..._incident', ...}
    raw_series_uris: Dict[str, str] = field(default_factory=dict)

    # ==================== EQUIPMENT (dyn:SHPBCompression form) ====================
    equipment_form_data: Optional[Dict[str, Any]] = None
    equipment_properties: Optional[Dict[str, Any]] = None  # Cached bar/gauge props

    # ==================== PULSE CHARACTERISTICS (computed from equipment) ====================
    # Keys: pulse_duration, pulse_length, pulse_speed, pulse_strain_amplitude,
    #        pulse_stress_amplitude, pulse_points
    pulse_characteristics: Optional[Dict[str, Any]] = None

    # ==================== PULSE DETECTION (3x dyn:PulseDetectionParams forms) ====================
    detection_form_data: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # {'incident': {prop_uri->val}, 'transmitted': {...}, 'reflected': {...}}
    pulse_windows: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    # ==================== SEGMENTATION (dyn:SegmentationParams form) ====================
    segmentation_form_data: Optional[Dict[str, Any]] = None
    segmented_pulses: Dict[str, np.ndarray] = field(default_factory=dict)
    centering_shifts: Dict[str, int] = field(default_factory=dict)

    # ==================== ALIGNMENT (dyn:AlignmentParams form) ====================
    alignment_form_data: Optional[Dict[str, Any]] = None
    aligned_pulses: Dict[str, np.ndarray] = field(default_factory=dict)
    time_vector: Optional[np.ndarray] = None

    # ==================== RESULTS (enriched calculation output) ====================
    # {key: {'data': array, 'series_type': uri, 'unit': uri, 'derived_from': [uris], ...}}
    enriched_results: Optional[Dict[str, Dict[str, Any]]] = None
    # Flat results dict in **display units** (MegaPA, MilliM, MilliSEC, …)
    # — consumed by plots, CSV export, characteristic labels.
    calculation_results: Optional[Dict[str, np.ndarray]] = None
    # Same keys/shape as `calculation_results`, but values in **SI units**
    # (Pa, m, s, 1/s, K, N).  Sole consumer is the metrics bridge — keeping
    # SI here removes the broken display→SI roundtrip in
    # `metrics.bridge.extract_metrics_inputs`.
    calculation_results_si: Optional[Dict[str, np.ndarray]] = None
    equilibrium_form_data: Optional[Dict[str, Any]] = None  # dyn:EquilibriumMetrics (legacy)
    metrics_form_data: Optional[Dict[str, Any]] = None  # dyn:ScienceTrustCard (DQV)
    metrics_result: Optional[Any] = None  # MetricsResult (for GUI display without re-parsing)

    # ==================== TUKEY (alpha stored directly on SHPBCompression) =====
    tukey_form_data: Optional[Dict[str, Any]] = None
    tapered_pulses: Dict[str, np.ndarray] = field(default_factory=dict)

    # Windowed + processed series URIs (populated by results page)
    windowed_series_uris: Dict[str, str] = field(default_factory=dict)
    processed_series_uris: Dict[str, str] = field(default_factory=dict)
    processed_file_uri: Optional[str] = None

    # ==================== CUMULATIVE VALIDATION GRAPHS ====================
    # Each wizard page stores its partial RDF graph here under a key
    # (e.g., "raw_data", "equipment", "pulse_detection").  The base-page
    # validation merges all stored graphs to give each step a cumulative view.
    page_graphs: Dict[str, Any] = field(default_factory=dict)

    # ==================== LOAD STATE ====================
    _loaded_from_previous: bool = False

    # ==================== EXPORT ====================
    test_id: Optional[str] = None
    export_form_data: Optional[Dict[str, Any]] = None  # validity, test_type
    exported_file_path: Optional[Path] = None

    # ==================== INITIALISATION ====================

    def __post_init__(self) -> None:
        """Default ``pathway_shape`` to the SHPB pathway shape URI.

        Both elastic and material SHPB runs target the same SHACL
        pathway shape (``dyn:SHPBCompressionShape``); the ``is_elastic``
        flag distinguishes them at the data-graph level via the absence
        of ``dyn:performedOn`` and the conditional
        ``dyn:ReflectedDetectionRequiredConstraint`` SPARQL rule.
        """
        if self.pathway_shape is None:
            self.pathway_shape = _SHPB_PATHWAY_SHAPE

    # ==================== ACCESSOR HELPERS ====================

    def get_equipment_value(self, property_name: str) -> Any:
        """Read a value from equipment form data.

        Args:
            property_name: Local name without namespace, e.g. 'hasStrikerBar'

        Returns:
            The value or None if not found
        """
        if not self.equipment_form_data:
            return None
        return self.equipment_form_data.get(f"{DYN_NS}{property_name}")

    def get_detection_param(self, pulse_type: str, property_name: str) -> Any:
        """Read detection param from form data.

        Args:
            pulse_type: 'incident', 'transmitted', or 'reflected'
            property_name: Local name without namespace
        """
        form = self.detection_form_data.get(pulse_type, {})
        return form.get(f"{DYN_NS}{property_name}")

    def get_segmentation_param(self, property_name: str) -> Any:
        """Read segmentation param from form data."""
        if not self.segmentation_form_data:
            return None
        return self.segmentation_form_data.get(f"{DYN_NS}{property_name}")

    def get_alignment_param(self, property_name: str) -> Any:
        """Read alignment param from form data."""
        if not self.alignment_form_data:
            return None
        return self.alignment_form_data.get(f"{DYN_NS}{property_name}")

    def get_metric(self, metric_name: str) -> Any:
        """Read a metric value from the ScienceTrustCard metrics result.

        Args:
            metric_name: Metric name (e.g. 'FBC_Plateau', 'CCC', 'GDI').

        Returns:
            MetricValue or None.
        """
        if not self.metrics_result:
            return None
        return self.metrics_result.metrics.get(metric_name)

    def has_metrics(self) -> bool:
        """Check if contextual validity metrics have been computed."""
        return self.metrics_result is not None

    def get_tukey_param(self, property_name: str) -> Any:
        """Read Tukey window param from form data."""
        if not self.tukey_form_data:
            return None
        return self.tukey_form_data.get(f"{DYN_NS}{property_name}")

    # ==================== CHECK METHODS ====================

    def has_raw_data(self) -> bool:
        """Check if raw data has been loaded."""
        return self.raw_df is not None and not self.raw_df.empty

    def has_detected_pulses(self) -> bool:
        """Check if all required pulse windows have been detected."""
        if self.is_elastic:
            required = {'incident', 'transmitted'}
        else:
            required = {'incident', 'transmitted', 'reflected'}
        return required <= set(self.pulse_windows.keys())

    def has_segmented_pulses(self) -> bool:
        """Check if all required pulses have been segmented."""
        if self.is_elastic:
            required = {'incident', 'transmitted'}
        else:
            required = {'incident', 'transmitted', 'reflected'}
        return required <= set(self.segmented_pulses.keys())

    def has_aligned_pulses(self) -> bool:
        """Check if all required pulses have been aligned."""
        if self.is_elastic:
            required = {'incident', 'transmitted'}
        else:
            required = {'incident', 'transmitted', 'reflected'}
        return required <= set(self.aligned_pulses.keys())

    def has_results(self) -> bool:
        """Check if stress-strain results have been calculated."""
        return self.enriched_results is not None or self.calculation_results is not None

    def get_raw_signal(self, signal_type: str) -> Optional[np.ndarray]:
        """Get raw signal array by type.

        Args:
            signal_type: 'time', 'incident', or 'transmitted'

        Returns:
            Signal array or None if not available
        """
        if self.raw_df is None:
            return None

        col_name = self.column_mapping.get(signal_type)
        if col_name and col_name in self.raw_df.columns:
            return self.raw_df[col_name].values

        return None

    def get_equipment_property(self, component: str, property_name: str) -> Any:
        """Get equipment property by component and property name.

        Args:
            component: 'striker_bar', 'incident_bar', 'transmission_bar',
                      'incident_gauge', 'transmission_gauge'
            property_name: Property to retrieve (e.g., 'wave_speed', 'gauge_factor')

        Returns:
            Property value or None
        """
        if self.equipment_properties is None:
            return None

        component_props = self.equipment_properties.get(component, {})
        return component_props.get(property_name)

    # ==================== STATE MANAGEMENT ====================

    def reset_from_stage(self, stage: int) -> None:
        """Reset state from a specific stage onwards (for re-analysis).

        Args:
            stage: Stage number (1-12) to reset from
        """
        if stage <= 1:
            self.is_elastic = False
            self._loaded_from_previous = False
            # Clear cumulative validation graphs from all stages
            self.page_graphs = {}

        if stage <= 2:
            self.raw_df = None
            self.csv_file_path = None
            self.csv_separator = ","
            self.column_mapping = {}
            self.unit_mapping = {}
            self.sampling_interval = None
            self.total_samples = None
            self.raw_file_metadata = None
            self.gauge_mapping = {}
            self.daq_config = None
            self.raw_series_uris = {}

        if stage <= 3:
            self.equipment_form_data = None
            self.equipment_properties = None
            self.pulse_characteristics = None

        if stage <= 5:
            self.detection_form_data = {}
            self.pulse_windows = {}

        if stage <= 6:
            self.segmentation_form_data = None
            self.segmented_pulses = {}
            self.centering_shifts = {}

        if stage <= 7:
            self.alignment_form_data = None
            self.aligned_pulses = {}
            self.time_vector = None

        if stage <= 9:
            self.enriched_results = None
            self.calculation_results = None
            self.calculation_results_si = None
            self.equilibrium_form_data = None
            self.metrics_form_data = None
            self.metrics_result = None
            self.windowed_series_uris = {}
            self.processed_series_uris = {}
            self.processed_file_uri = None

        if stage <= 10:
            self.tukey_form_data = None
            self.tapered_pulses = {}

        if stage <= 12:
            self.test_id = None
            self.export_form_data = None
            self.exported_file_path = None
