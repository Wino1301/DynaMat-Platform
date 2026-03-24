"""
SHPB IO module for RDF data extraction and test ingestion.

Architecture:
- SpecimenLoader: Bridge to RDF ontology for loading specimen data
- CSVDataHandler: DataFrame validation and CSV file management

Extracted modules:
- rdf_helpers: Type conversion utilities for RDF Literals
- series_config: SERIES_METADATA constant and DataSeriesBuilder class
"""

from .specimen_loader import SpecimenLoader
from .csv_data_handler import CSVDataHandler

# Extracted modules
from .rdf_helpers import ensure_typed_literal, apply_type_conversion_to_dict
from .series_config import SERIES_METADATA, DataSeriesBuilder

__all__ = [
    # Core exports
    'SpecimenLoader',
    'CSVDataHandler',
    # Utility exports
    'ensure_typed_literal',
    'apply_type_conversion_to_dict',
    'SERIES_METADATA',
    'DataSeriesBuilder',
]
