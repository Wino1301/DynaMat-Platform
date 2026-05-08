"""SHPB Contextual Validity Metrics — Pure Python computation layer.

Public API re-exports — no orchestration code lives here.  See
``evaluator.py`` for ``evaluate_all`` / ``evaluate_elastic`` bodies, the
nine ``stage_*.py`` modules for individual metric formulae, ``bridge.py``
for the analysis-state ↔ MetricsResult ↔ DQV form-data adapters, and
``thresholds.py`` for assessment cutoffs + the ``Assessment`` NamedTuple.

The whole package operates on pre-extracted SI scalars + numpy arrays;
no RDF, no Qt.  The canonical caller is the SHPB wizard's results page,
which routes through ``metrics.bridge.extract_metrics_inputs`` to pull
SI inputs from ``SHPBAnalysisState`` and feed them to ``evaluate_all``.
"""

from .dataclasses import MetricValue, MetricsResult, ScienceWindow
from .evaluator import evaluate_all, evaluate_elastic

__all__ = [
    'evaluate_all',
    'evaluate_elastic',
    'MetricsResult',
    'MetricValue',
    'ScienceWindow',
]
