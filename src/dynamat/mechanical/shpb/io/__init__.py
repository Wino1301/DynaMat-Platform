"""
SHPB IO module for RDF data extraction and test ingestion.

Architecture:
- SpecimenLoader: Bridge to RDF ontology for loading specimen data
- CSVDataHandler: DataFrame validation and CSV file management
- series_config: SERIES_METADATA constant and metadata loading functions
"""

from .specimen_loader import SpecimenLoader
from .csv_data_handler import CSVDataHandler
from .series_config import SERIES_METADATA

__all__ = [
    'SpecimenLoader',
    'CSVDataHandler',
    'SERIES_METADATA',
]
