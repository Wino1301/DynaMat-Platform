"""SHPB contextual-validity metrics — pure-Python computation layer.

Role
----
Implements the multi-stage trust-card scoring pipeline that consumes
SI-valued calculator output + setup metadata and produces a
:class:`MetricsResult` carrying the named metrics (40 of the 41
``dqv:Metric`` individuals on a specimen test, 11 on an elastic test;
counts in ``ontology/class_individuals/metrics_individuals.ttl``) +
fitness / diagnostic annotations.  No RDF, no Qt — the package is fed by
:mod:`metrics.bridge` (which adapts ``SHPBAnalysisState`` to the
evaluator's kwargs shape) and consumed by the same module's
``metrics_result_to_form_data`` for DQV serialisation downstream.

Ontology Terms
--------------
None directly read or written by the package itself — every URI
touched by the pipeline (``dyn:Metric_*`` measurement BNodes,
``dyn:hasScienceWindow*`` scalars, ``dqv:hasQualityMeasurement`` /
``dqv:hasQualityAnnotation`` BNode lists) is materialised in
:mod:`metrics.bridge` at form-data assembly time.  See the bridge's
module docstring for the full URI inventory.

Related Modules
---------------
- :mod:`mechanical.shpb.core.stress_strain` — produces the SI arrays
  consumed via ``state.calculation_results_si``.
- :mod:`gui.widgets.analysis.shpb.pages.results_page` — sole live
  caller; routes through bridge → evaluate_all → bridge.
- :mod:`gui.parsers.instance_writer` — downstream consumer of the
  form-data dict produced by ``metrics_result_to_form_data``.

Public API
----------
- :func:`evaluate_all`
- :func:`evaluate_elastic`
- :class:`MetricsResult`
- :class:`MetricValue`
- :class:`ScienceWindow`

See Also
--------
- :mod:`metrics.evaluator` — orchestration bodies for both evaluator
  entry points.
- :mod:`metrics.bridge` — analysis-state ↔ form-data adapter.
- :mod:`metrics.thresholds` — every numeric cutoff + the
  ``Assessment`` NamedTuple.
- :mod:`metrics.science_window` — Stage 4's window definition.
- ``metrics/README.md`` — full per-stage metric inventory.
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
