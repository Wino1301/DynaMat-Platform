"""
SHPB IO module for RDF data extraction and test ingestion.

Architecture:
- SpecimenLoader: Bridge to RDF ontology for loading specimen data
- CSVDataHandler: DataFrame validation and CSV file management
- series_config: SERIES_METADATA constant and metadata loading functions
- calculator_builder: Build a StressStrainCalculator from analysis state
- results_graph_builder: Build the windowed + processed DataSeries
  graph from calculator outputs
"""

from .calculator_builder import build_calculator
from .csv_data_handler import CSVDataHandler
from .results_graph_builder import build_series_graph
from .series_config import SERIES_METADATA
from .specimen_loader import SpecimenLoader

__all__ = [
    'SpecimenLoader',
    'CSVDataHandler',
    'SERIES_METADATA',
    'build_calculator',
    'build_series_graph',
]
