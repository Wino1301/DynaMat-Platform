"""
SHPB Data Series Configuration

Contains the SERIES_METADATA lookup table, SHPB_DERIVATION_MAP, and ontology-backed
metadata loading functions (get_series_metadata, get_windowed_series_metadata).

SERIES_METADATA is loaded from the ontology when available, with a fallback
to the hardcoded dictionary for robustness.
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
        'bar_displacement': ['transmitted'],
        'bar_force': ['transmitted'],
        'strain_rate': ['reflected'],
        'strain': ['reflected'],
        'stress': ['transmitted'],
        'true_strain_rate': ['reflected'],
        'true_strain': ['reflected'],
        'true_stress': ['transmitted', 'reflected'],
    },
    '3-wave': {
        'bar_displacement': ['incident', 'reflected'],
        'bar_force': ['incident', 'reflected'],
        'strain_rate': ['incident', 'reflected', 'transmitted'],
        'strain': ['incident', 'reflected', 'transmitted'],
        'stress': ['incident', 'reflected'],
        'true_strain_rate': ['incident', 'reflected', 'transmitted'],
        'true_strain': ['incident', 'reflected', 'transmitted'],
        'true_stress': ['incident', 'reflected', 'transmitted'],
    }
}


# ==================== FALLBACK SERIES METADATA ====================
# Hardcoded fallback used when ontology is unavailable
# Maps column names to their RDF metadata (aligned with ontology SeriesType pattern):
#   - unit: Full QUDT unit URI (matches dyn:hasUnit annotation on SeriesType individuals)
#   - quantity_kind: Full QUDT quantity kind URI (matches qudt:hasQuantityKind annotation)
# NOTE: Derivation chains (derived_from) are NOT included here - they are handled
# by SHPB_DERIVATION_MAP since derivations depend on the analysis method.
_FALLBACK_SERIES_METADATA = {
    # ===== RAW SIGNALS =====
    'time': {
        'series_type': 'https://dynamat.utep.edu/ontology#Time',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Time',
        'unit': 'http://qudt.org/vocab/unit/MilliSEC',
        'legend_name': 'Time',
        'class_uri': 'https://dynamat.utep.edu/ontology#RawSignal'
    },
    'incident': {
        'series_type': 'https://dynamat.utep.edu/ontology#IncidentPulse',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Voltage',
        'unit': 'http://qudt.org/vocab/unit/V',
        'legend_name': 'Incident Pulse',
        'class_uri': 'https://dynamat.utep.edu/ontology#RawSignal',
        'requires_gauge': True
    },
    'transmitted': {
        'series_type': 'https://dynamat.utep.edu/ontology#TransmittedPulse',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Voltage',
        'unit': 'http://qudt.org/vocab/unit/V',
        'legend_name': 'Transmitted Pulse',
        'class_uri': 'https://dynamat.utep.edu/ontology#RawSignal',
        'requires_gauge': True
    },

    # ===== 1-WAVE PROCESSED DATA =====
    'bar_displacement_1w': {
        'series_type': 'https://dynamat.utep.edu/ontology#BarDisplacement',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Length',
        'unit': 'http://qudt.org/vocab/unit/MilliM',
        'legend_name': 'Bar Displacement (1-wave)',
        'analysis_method': '1-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'bar_force_1w': {
        'series_type': 'https://dynamat.utep.edu/ontology#BarForce',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Force',
        'unit': 'http://qudt.org/vocab/unit/N',
        'legend_name': 'Bar Force (1-wave)',
        'analysis_method': '1-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'strain_rate_1w': {
        'series_type': 'https://dynamat.utep.edu/ontology#StrainRate',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/StrainRate',
        'unit': 'http://qudt.org/vocab/unit/PER-SEC',
        'legend_name': 'Strain Rate (1-wave)',
        'analysis_method': '1-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'strain_1w': {
        'series_type': 'https://dynamat.utep.edu/ontology#Strain',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Dimensionless',
        'unit': 'http://qudt.org/vocab/unit/UNITLESS',
        'legend_name': 'Engineering Strain (1-wave)',
        'analysis_method': '1-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'stress_1w': {
        'series_type': 'https://dynamat.utep.edu/ontology#Stress',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Stress',
        'unit': 'http://qudt.org/vocab/unit/MegaPA',
        'legend_name': 'Engineering Stress (1-wave)',
        'analysis_method': '1-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'true_strain_rate_1w': {
        'series_type': 'https://dynamat.utep.edu/ontology#TrueStrainRate',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/StrainRate',
        'unit': 'http://qudt.org/vocab/unit/PER-SEC',
        'legend_name': 'True Strain Rate (1-wave)',
        'analysis_method': '1-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'true_strain_1w': {
        'series_type': 'https://dynamat.utep.edu/ontology#TrueStrain',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Dimensionless',
        'unit': 'http://qudt.org/vocab/unit/UNITLESS',
        'legend_name': 'True Strain (1-wave)',
        'analysis_method': '1-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'true_stress_1w': {
        'series_type': 'https://dynamat.utep.edu/ontology#TrueStress',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Stress',
        'unit': 'http://qudt.org/vocab/unit/MegaPA',
        'legend_name': 'True Stress (1-wave)',
        'analysis_method': '1-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },

    # ===== 3-WAVE PROCESSED DATA =====
    'bar_displacement_3w': {
        'series_type': 'https://dynamat.utep.edu/ontology#BarDisplacement',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Length',
        'unit': 'http://qudt.org/vocab/unit/MilliM',
        'legend_name': 'Bar Displacement (3-wave)',
        'analysis_method': '3-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'bar_force_3w': {
        'series_type': 'https://dynamat.utep.edu/ontology#BarForce',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Force',
        'unit': 'http://qudt.org/vocab/unit/N',
        'legend_name': 'Bar Force (3-wave)',
        'analysis_method': '3-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'strain_rate_3w': {
        'series_type': 'https://dynamat.utep.edu/ontology#StrainRate',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/StrainRate',
        'unit': 'http://qudt.org/vocab/unit/PER-SEC',
        'legend_name': 'Strain Rate (3-wave)',
        'analysis_method': '3-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'strain_3w': {
        'series_type': 'https://dynamat.utep.edu/ontology#Strain',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Dimensionless',
        'unit': 'http://qudt.org/vocab/unit/UNITLESS',
        'legend_name': 'Engineering Strain (3-wave)',
        'analysis_method': '3-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'stress_3w': {
        'series_type': 'https://dynamat.utep.edu/ontology#Stress',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Stress',
        'unit': 'http://qudt.org/vocab/unit/MegaPA',
        'legend_name': 'Engineering Stress (3-wave)',
        'analysis_method': '3-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'true_strain_rate_3w': {
        'series_type': 'https://dynamat.utep.edu/ontology#TrueStrainRate',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/StrainRate',
        'unit': 'http://qudt.org/vocab/unit/PER-SEC',
        'legend_name': 'True Strain Rate (3-wave)',
        'analysis_method': '3-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'true_strain_3w': {
        'series_type': 'https://dynamat.utep.edu/ontology#TrueStrain',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Dimensionless',
        'unit': 'http://qudt.org/vocab/unit/UNITLESS',
        'legend_name': 'True Strain (3-wave)',
        'analysis_method': '3-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    },
    'true_stress_3w': {
        'series_type': 'https://dynamat.utep.edu/ontology#TrueStress',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Stress',
        'unit': 'http://qudt.org/vocab/unit/MegaPA',
        'legend_name': 'True Stress (3-wave)',
        'analysis_method': '3-wave',
        'class_uri': 'https://dynamat.utep.edu/ontology#ProcessedData'
    }
}


# ==================== FALLBACK WINDOWED SERIES METADATA ====================
# Hardcoded fallback used when ontology is unavailable for windowed series
_FALLBACK_WINDOWED_METADATA = {
    'time_windowed': {
        'series_type': 'https://dynamat.utep.edu/ontology#WindowedTime',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Time',
        'unit': 'http://qudt.org/vocab/unit/MilliSEC',
        'legend_name': 'Time (Windowed)',
        'raw_source': 'time'
    },
    'incident_windowed': {
        'series_type': 'https://dynamat.utep.edu/ontology#WindowedIncidentPulse',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Dimensionless',
        'unit': 'http://qudt.org/vocab/unit/UNITLESS',
        'legend_name': 'Incident Pulse (Windowed)',
        'raw_source': 'incident',
        'requires_gauge': True
    },
    'transmitted_windowed': {
        'series_type': 'https://dynamat.utep.edu/ontology#WindowedTransmittedPulse',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Dimensionless',
        'unit': 'http://qudt.org/vocab/unit/UNITLESS',
        'legend_name': 'Transmitted Pulse (Windowed)',
        'raw_source': 'transmitted',
        'requires_gauge': True
    },
    'reflected_windowed': {
        'series_type': 'https://dynamat.utep.edu/ontology#WindowedReflectedPulse',
        'quantity_kind': 'http://qudt.org/vocab/quantitykind/Dimensionless',
        'unit': 'http://qudt.org/vocab/unit/UNITLESS',
        'legend_name': 'Reflected Pulse (Windowed)',
        'raw_source': 'incident',  # Reflected pulse is on incident bar
        'requires_gauge': True
    }
}


# ==================== LAZY-LOADED ONTOLOGY METADATA ====================
_series_metadata_cache = None
_windowed_metadata_cache = None


def get_series_metadata() -> Dict[str, Dict[str, Any]]:
    """
    Load series metadata from ontology, with fallback to hardcoded dict.

    Returns:
        Dict mapping column names to their RDF metadata for DataSeries creation.
        Tries ontology first, falls back to _FALLBACK_SERIES_METADATA.
    """
    global _series_metadata_cache

    if _series_metadata_cache is None:
        try:
            from dynamat.ontology import OntologyManager
            manager = OntologyManager()
            _series_metadata_cache = manager.domain_queries.get_series_metadata_for_shpb()
            logger.info(f"Loaded {len(_series_metadata_cache)} series metadata entries from ontology")
        except Exception as e:
            logger.warning(f"Ontology load failed: {e}, using fallback SERIES_METADATA")
            _series_metadata_cache = _FALLBACK_SERIES_METADATA

    return _series_metadata_cache


def get_windowed_series_metadata() -> Dict[str, Dict[str, Any]]:
    """
    Load windowed series metadata from ontology, with fallback to hardcoded dict.

    Returns:
        Dict mapping windowed column names (e.g., 'incident_windowed') to metadata:
            - series_type: dyn:SeriesType URI
            - quantity_kind: QUDT quantity kind
            - unit: QUDT unit
            - legend_name: Display legend
            - raw_source: Source raw column name
            - requires_gauge: Whether strain gauge is required
    """
    global _windowed_metadata_cache

    if _windowed_metadata_cache is None:
        try:
            from dynamat.ontology import OntologyManager
            manager = OntologyManager()
            _windowed_metadata_cache = manager.domain_queries.get_windowed_series_metadata()
            logger.info(f"Loaded {len(_windowed_metadata_cache)} windowed metadata entries from ontology")
        except Exception as e:
            logger.warning(f"Ontology load failed for windowed metadata: {e}, using fallback")
            _windowed_metadata_cache = _FALLBACK_WINDOWED_METADATA

    return _windowed_metadata_cache


class _SeriesMetadataProxy:
    """
    Proxy class for backwards-compatible SERIES_METADATA access.

    Provides dict-like interface that loads from ontology on first access.
    Existing code using SERIES_METADATA['stress_1w'] continues to work.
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


# Backwards-compatible module-level export
SERIES_METADATA = _SeriesMetadataProxy()
