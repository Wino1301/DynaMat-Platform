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
- :mod:`dynamat.mechanical.shpb.io.ttl_loader` — rebuilds an
  :class:`SHPBAnalysisState` from an existing TTL for re-analysis; this
  class is the wizard's implementation of its :class:`SHPBStateLike`
  protocol
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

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

_DYN_PREFIX = "dyn:"

# Slots whose value is a runtime object or a whole per-stage form dict,
# rather than an entry inside one, so they cannot be found by looking a
# property IRI up in the form data.  Maps the slot URI to a presence test
# over the state.  Everything else (bars, gauges, striker velocity, ...)
# resolves generically through the form dicts in ``SHPBAnalysisState.has``.
_DERIVED_SLOTS: Dict[str, Callable[["SHPBAnalysisState"], bool]] = {
    "dyn:performedOn": lambda s: bool(s.specimen_uri),
    "dyn:hasDataSeries": lambda s: s.has_raw_data(),
    "dyn:hasSamplingInterval": lambda s: s.sampling_interval is not None,
    "dyn:hasIncidentDetectionParams": lambda s: bool(s.detection_form_data.get("incident")),
    "dyn:hasTransmittedDetectionParams": lambda s: bool(s.detection_form_data.get("transmitted")),
    "dyn:hasReflectedDetectionParams": lambda s: bool(s.detection_form_data.get("reflected")),
    "dyn:hasSegmentationParams": lambda s: bool(s.segmentation_form_data),
    "dyn:hasAlignmentParams": lambda s: bool(s.alignment_form_data),
    "dyn:hasScienceTrustCard": lambda s: bool(s.metrics_form_data),
}

# Slots the elastic (bar-on-bar) pathway never fills: there is no specimen,
# so ``dyn:performedOn`` is absent from the data graph by design.
_ELASTIC_NOT_APPLICABLE: Tuple[str, ...] = ("dyn:performedOn",)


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
    # The windows in use (pipeline.settle_windows): the operator's
    # (user_windows) over the detector's (computed_windows), kept as an
    # operator value pair on the record (io.operator_values, 2026-10-19).
    pulse_windows: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    computed_windows: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    user_windows: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    # The settings an operator set over the computed ones (io.operator_values.slot
    # keys: each pulse's detection settings, the segmentation settings,
    # dyn:hasFrontThreshold); the others are recomputed (pipeline.computed_settings).
    operator_settings: Dict[str, Any] = field(default_factory=dict)

    # ==================== SEGMENTATION (dyn:SegmentationParams form) ====================
    segmentation_form_data: Optional[Dict[str, Any]] = None
    segmented_pulses: Dict[str, np.ndarray] = field(default_factory=dict)
    centering_shifts: Dict[str, int] = field(default_factory=dict)
    # Each segment's first raw sample (pipeline.expected_shifts: the geometric
    # search box of a new analysis, as the headless pipeline keeps it).
    segment_raw_starts: Dict[str, int] = field(default_factory=dict)

    # ==================== ALIGNMENT (dyn:AlignmentParams form) ====================
    alignment_form_data: Optional[Dict[str, Any]] = None
    aligned_pulses: Dict[str, np.ndarray] = field(default_factory=dict)
    time_vector: Optional[np.ndarray] = None
    # The applied shifts, front index and the search that chose them
    # (dynamat.mechanical.shpb.io.shift_search.ShiftSearch): the alignment's
    # results; alignment_form_data holds only its inputs (and requested box).
    shift_search: Optional[Any] = None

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
    # The test TTL "Load Previous Test" read (set by TestTTLLoader on
    # success).  _loaded_from_previous cannot tell a load apart: the
    # specimen page also sets it for "Start New Analysis" and for a new
    # elastic test, to skip the prompt.  The export page writes an edit
    # (stored creation stamps kept) only back onto this file.
    loaded_test_ttl: Optional[Path] = None
    # The loaded record's dyn:AlignmentParams as stored (TestTTLLoader; None
    # without one).  alignment_form_data is what the alignment page edits;
    # pipeline.search_mode compares the two: unchanged search inputs replay
    # the stored search, a changed one runs the ensemble.
    loaded_alignment_form_data: Optional[Dict[str, Any]] = None
    # The loaded record's ShiftSearch (TestTTLLoader; None without one): a
    # replay that reproduces it keeps its evidence (pipeline.align_shifts).
    loaded_shift_search: Optional[Any] = None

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

    # ==================== SLOT CONTRACT ====================

    def has(self, prop_uri: str) -> bool:
        """
        Test whether a slot is filled, looking through the federated storage.

        See Also
        --------
        AnalysisStateBase.has : Base contract (``_slots`` only).

        Notes
        -----
        This is what lets a page's ``REQUIRES`` be checked against the data
        the wizard really holds.  Resolution order: the inherited
        ``_slots``; then :data:`_DERIVED_SLOTS` for slots held as runtime
        objects or whole per-stage dicts; then, for any other ``dyn:``
        property, a non-empty entry under its full IRI in one of the
        per-stage form dicts.  The last step is generic on purpose: a new
        equipment property declared in the ontology is checkable without
        touching this class.
        """
        if super().has(prop_uri):
            return True
        derived = _DERIVED_SLOTS.get(prop_uri)
        if derived is not None:
            return derived(self)
        if not prop_uri.startswith(_DYN_PREFIX):
            return False
        iri = f"{DYN_NS}{prop_uri[len(_DYN_PREFIX):]}"
        return any(
            form.get(iri) not in (None, "", [], {})
            for form in (
                self.equipment_form_data,
                self.segmentation_form_data,
                self.alignment_form_data,
                self.metrics_form_data,
                self.export_form_data,
            )
            if form
        )

    def missing(self, required_uris: list[str] | tuple[str, ...]) -> list[str]:
        """
        Return the required slots that are unset and apply to this pathway.

        See Also
        --------
        AnalysisStateBase.missing : Base contract.

        Notes
        -----
        An elastic run has no specimen, so ``dyn:performedOn`` is not
        reported missing when :attr:`is_elastic` is set; the same absence
        is what the SHACL pathway shape expects at save time.
        """
        absent = super().missing(required_uris)
        if self.is_elastic:
            absent = [uri for uri in absent if uri not in _ELASTIC_NOT_APPLICABLE]
        return absent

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
            self.computed_windows = {}
            self.user_windows = {}
            self.operator_settings = {k: v for k, v in self.operator_settings.items() if "|" not in k}

        if stage <= 6:
            self.segmentation_form_data = None
            self.segmented_pulses = {}
            self.centering_shifts = {}
            self.segment_raw_starts = {}
            for name in ("hasSegmentPoints", "hasSegmentThreshold", "hasSegmentSignTolerance"):
                self.operator_settings.pop(f"{DYN_NS}{name}", None)

        if stage <= 7:
            self.alignment_form_data = None
            self.aligned_pulses = {}
            self.time_vector = None
            self.shift_search = None
            self.operator_settings.pop(f"{DYN_NS}hasFrontThreshold", None)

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

        if stage <= 12:
            self.test_id = None
            self.loaded_test_ttl = None
            self.loaded_alignment_form_data = None
            self.loaded_shift_search = None
            self.export_form_data = None
            self.exported_file_path = None
