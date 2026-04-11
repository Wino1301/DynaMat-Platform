"""
SHPB Data Series Configuration

Contains the SHPB_DERIVATION_MAP and ontology-backed metadata loading functions
(get_series_metadata, get_windowed_series_metadata).

Series metadata is loaded from the ontology — no hardcoded fallbacks.
The ontology is the single source of truth for series types, units,
and quantity kinds.
"""

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


# ==================== SHPB DERIVATION MAPPING ====================
# Defines which windowed signals are used to compute each processed series
# for each analysis method. Based on Kolsky bar equations (see stress_strain.py).
#
# 1-Wave Analysis:
#   - Strain quantities derive from REFLECTED pulse (not incident!)
#   - Stress quantities derive from TRANSMITTED pulse
#   - True stress uses both transmitted and reflected
#
# 3-Wave Analysis:
#   - All quantities use all three signals (incident, reflected, transmitted)
#   - Bar displacement/force use incident + reflected only

SHPB_DERIVATION_MAP = {
    '1-wave': {
        'particle_velocity': ['transmitted'],
        'bar_displacement': ['transmitted'],
        'bar_force': ['transmitted'],
        'strain_rate': ['reflected'],
        'strain': ['reflected'],
        'stress': ['transmitted'],
        'true_strain_rate': ['reflected'],
        'true_strain': ['reflected'],
        'true_stress': ['transmitted', 'reflected'],
        'strain_energy_density': ['reflected', 'transmitted'],
        'power_density': ['reflected', 'transmitted'],
        'work_hardening_rate': ['reflected', 'transmitted'],
        'instantaneous_length': ['reflected'],
        'instantaneous_area': ['reflected'],
        'total_absorbed_energy': ['reflected', 'transmitted'],
        'specific_energy_absorption': ['reflected', 'transmitted'],
        'adiabatic_temp_rise': ['reflected', 'transmitted'],
    },
    '3-wave': {
        'particle_velocity': ['incident', 'reflected'],
        'bar_displacement': ['incident', 'reflected'],
        'bar_force': ['incident', 'reflected'],
        'strain_rate': ['incident', 'reflected', 'transmitted'],
        'strain': ['incident', 'reflected', 'transmitted'],
        'stress': ['incident', 'reflected'],
        'true_strain_rate': ['incident', 'reflected', 'transmitted'],
        'true_strain': ['incident', 'reflected', 'transmitted'],
        'true_stress': ['incident', 'reflected', 'transmitted'],
        'strain_energy_density': ['incident', 'reflected', 'transmitted'],
        'power_density': ['incident', 'reflected', 'transmitted'],
        'work_hardening_rate': ['incident', 'reflected', 'transmitted'],
        'instantaneous_length': ['incident', 'reflected', 'transmitted'],
        'instantaneous_area': ['incident', 'reflected', 'transmitted'],
        'total_absorbed_energy': ['incident', 'reflected', 'transmitted'],
        'specific_energy_absorption': ['incident', 'reflected', 'transmitted'],
        'adiabatic_temp_rise': ['incident', 'reflected', 'transmitted'],
    },
    # Face velocities are analysis-independent (use raw pulses directly)
    'face_velocities': {
        'input_face_velocity': ['incident', 'reflected'],
        'output_face_velocity': ['transmitted'],
        'deformation_velocity': ['incident', 'reflected', 'transmitted'],
    }
}


# ==================== UNCERTAINTY KEY MAPPING ====================
# Maps base series names to the calculator result key that holds the
# relative standard uncertainty for that series.  Used by _build_series_graph
# to attach qudt:relativeStandardUncertainty to each processed DataSeries.
#
# Most follow "relative_uncertainty_{base_name}" but several share an
# upstream channel (e.g. bar_displacement uses velocity uncertainty).

UNCERTAINTY_KEY_MAP: Dict[str, str] = {
    'stress': 'relative_uncertainty_stress',
    'true_stress': 'relative_uncertainty_true_stress',
    'strain': 'relative_uncertainty_strain',
    'true_strain': 'relative_uncertainty_true_strain',
    'strain_rate': 'relative_uncertainty_strain_rate',
    'true_strain_rate': 'relative_uncertainty_true_strain_rate',
    'particle_velocity': 'relative_uncertainty_velocity',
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


# ==================== LAZY-LOADED ONTOLOGY METADATA ====================
_series_metadata_cache = None
_windowed_metadata_cache = None


def get_series_metadata() -> Dict[str, Dict[str, Any]]:
    """
    Load series metadata from ontology.

    Returns:
        Dict mapping column names to their RDF metadata for DataSeries creation.

    Raises:
        RuntimeError: If ontology cannot be loaded.
    """
    global _series_metadata_cache

    if _series_metadata_cache is None:
        from dynamat.ontology import OntologyManager
        manager = OntologyManager()
        _series_metadata_cache = manager.domain_queries.get_series_metadata_for_shpb()
        logger.info(f"Loaded {len(_series_metadata_cache)} series metadata entries from ontology")

    return _series_metadata_cache


def get_windowed_series_metadata() -> Dict[str, Dict[str, Any]]:
    """
    Load windowed series metadata from ontology.

    Returns:
        Dict mapping windowed column names (e.g., 'incident_windowed') to metadata:
            - series_type: dyn:SeriesType URI
            - quantity_kind: QUDT quantity kind
            - unit: QUDT unit
            - legend_name: Display legend
            - raw_source: Source raw column name
            - requires_gauge: Whether strain gauge is required

    Raises:
        RuntimeError: If ontology cannot be loaded.
    """
    global _windowed_metadata_cache

    if _windowed_metadata_cache is None:
        from dynamat.ontology import OntologyManager
        manager = OntologyManager()
        _windowed_metadata_cache = manager.domain_queries.get_windowed_series_metadata()
        logger.info(f"Loaded {len(_windowed_metadata_cache)} windowed metadata entries from ontology")

    return _windowed_metadata_cache


class _SeriesMetadataProxy:
    """
    Proxy class for dict-like SERIES_METADATA access.

    Provides dict-like interface that loads from ontology on first access.
    """

    def __getitem__(self, key: str) -> Dict[str, Any]:
        return get_series_metadata()[key]

    def __contains__(self, key: str) -> bool:
        return key in get_series_metadata()

    def __len__(self) -> int:
        return len(get_series_metadata())

    def __iter__(self):
        return iter(get_series_metadata())

    def keys(self):
        return get_series_metadata().keys()

    def values(self):
        return get_series_metadata().values()

    def items(self):
        return get_series_metadata().items()

    def get(self, key: str, default=None):
        return get_series_metadata().get(key, default)


SERIES_METADATA = _SeriesMetadataProxy()
