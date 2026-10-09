"""SHPB (Split Hopkinson Pressure Bar) analysis package — facade over core / io / metrics.

Role
----
Top-level container for the DynaMat SHPB toolkit.  Three subpackages
divide responsibility along the I/O ↔ analysis ↔ assessment seams:

- :mod:`dynamat.mechanical.shpb.core` — pure-Python signal-processing
  primitives (pulse detection, alignment, stress-strain computation,
  Tukey tapering, pulse-characteristic theory); no RDF / Qt coupling.
- :mod:`dynamat.mechanical.shpb.io` — bridges between raw CSV / RDF
  and the ``core`` pipeline (specimen loading, calculator assembly
  with SI conversion, ``dyn:DataSeries`` graph writing, raw-signal
  CSV validation).
- :mod:`dynamat.mechanical.shpb.metrics` — multi-stage DQV trust-card
  scoring built on ``core`` calculator output (41 ``dqv:Metric``
  individuals across nine stages: critical pre-check → signal quality
  → preconditions → equilibrium → science window → conservation →
  sanity → posttest → annotations; counts in
  ``ontology/class_individuals/metrics_individuals.ttl``).

The package is dual-mode: notebooks consume ``core`` directly with
plain numpy inputs (no ontology required), and the SHPB wizard pages
drive the full ``io → core → metrics`` round-trip via the
ontology-backed assembly helpers.

For convenience this ``__init__`` re-exports the six user-facing
classes from ``core`` so notebook imports are one-liners::

    from dynamat.mechanical.shpb import (
        PulseDetector, PulseAligner, PulseCharacteristics,
        PulseCharacteristicsResult, StressStrainCalculator, TukeyWindow,
    )

The provenance trio (``ProvenanceRule`` / ``SHPB_PROVENANCE_RULES`` /
``walk_to_pulses``), every io entry point (``SpecimenLoader`` /
``CSVDataHandler`` / ``build_calculator`` / ``build_series_graph``),
and the metrics evaluators (``evaluate_all`` / ``evaluate_elastic`` /
``MetricsResult`` / ``MetricValue`` / ``ScienceWindow``) live on the
deeper subpackage import paths to keep this facade narrow and the
cold-start import graph cycle-free.

Ontology Terms
--------------
None directly read or written at the package facade level — see the
three subpackage docstrings for their respective URI inventories.
``core`` is ontology-free; ``io`` consumes specimen / equipment /
material individuals and writes ``dyn:DataSeries`` /
``dyn:AnalysisFile`` triples; ``metrics`` materialises
``dyn:Metric_*`` measurement BNodes plus ``dqv:hasQualityMeasurement``
/ ``dqv:hasQualityAnnotation`` lists through ``metrics.bridge``.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shpb` — wizard pages that drive
  the production round-trip.
- :mod:`dynamat.ontology.query.shpb_domain_queries` — SHPB-specific
  batch queries consumed by ``io.specimen_loader`` (and increasingly
  by ``io.calculator_builder`` / ``metrics.bridge`` directly).
- :mod:`dynamat.gui.dependencies.calculation_engine` — wraps
  :class:`PulseCharacteristics` for the dependency-driven pulse
  calculations exposed to the wizard.
- ``notebooks/shpb/`` — interactive notebooks consuming the ``core``
  + ``metrics`` API directly.

Public API
----------
- :class:`PulseDetector`
- :class:`PulseAligner`
- :class:`PulseCharacteristics`
- :class:`PulseCharacteristicsResult`
- :class:`StressStrainCalculator`
- :class:`TukeyWindow`

See Also
--------
- ``mechanical/shpb/README.md`` — package-level overview + subpackage
  table + dual-mode usage examples.
- ``mechanical/shpb/core/README.md`` — full signal-processing API
  reference and per-formula notes.
- ``mechanical/shpb/io/README.md`` — ontology bridge + SI round-trip
  pattern.
- ``mechanical/shpb/metrics/README.md`` — DQV trust-card scoring +
  per-stage metric inventory.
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
