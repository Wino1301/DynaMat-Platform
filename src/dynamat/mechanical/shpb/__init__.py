"""SHPB (Split Hopkinson Pressure Bar) Analysis Module

This module provides tools for analyzing SHPB experimental data:
- Pulse detection and segmentation
- Signal alignment
- Stress-strain calculation
- Tukey window tapering for ML applications

The module is designed to work standalone (without ontology) or
integrated with the DynaMat ontology via IO bridges.
"""

from .core import (
    PulseAligner,
    PulseCharacteristics,
    PulseCharacteristicsResult,
    PulseDetector,
    StressStrainCalculator,
    TukeyWindow,
)

__all__ = [
    'PulseDetector',
    'PulseAligner',
    'PulseCharacteristics',
    'PulseCharacteristicsResult',
    'StressStrainCalculator',
    'TukeyWindow',
]
