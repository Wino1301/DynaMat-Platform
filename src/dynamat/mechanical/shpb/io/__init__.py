"""
SHPB IO module for RDF data extraction and test ingestion.

Architecture:
- SpecimenLoader: Bridge to RDF ontology for loading specimen data
- CSVDataHandler: DataFrame validation and CSV file management

Extracted modules:
- rdf_helpers: Type conversion utilities for RDF Literals
- series_config: SERIES_METADATA constant and metadata loading functions
"""

from .specimen_loader import SpecimenLoader
from .csv_data_handler import CSVDataHandler

# Extracted modules
from .rdf_helpers import apply_type_conversion_to_dict
from .series_config import SERIES_METADATA

__all__ = [
    # Core exports
    'SpecimenLoader',
    'CSVDataHandler',
    # Utility exports
    'apply_type_conversion_to_dict',
    'SERIES_METADATA',
]
