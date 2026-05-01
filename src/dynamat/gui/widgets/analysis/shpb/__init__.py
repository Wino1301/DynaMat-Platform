"""
SHPB analysis wizard — multi-page pipeline for Split Hopkinson Pressure Bar tests.

Role
----
Multi-page :class:`QWizard` that walks the user through the platform's
SHPB analysis workflow: pick a specimen (or "no-specimen" for elastic
calibration), load raw oscilloscope traces, configure equipment,
detect / segment / align pulses, compute stress-strain curves and
science-trust-card metrics, optionally apply Tukey windowing, and
export to a SHACL-validated TTL under ``Config.SPECIMENS_DIR`` (or
``Config.ELASTIC_DIR`` for calibration runs).

Was located at ``widgets/shpb/`` until Phase 5a relocated it under
``widgets/analysis/shpb/`` so SHPB and strength-model calibration share
the same ``analysis/`` parent namespace. Phases 5b–5h continue the
refactor: doc pass on each page, ``REQUIRES``/``PROVIDES`` slot
declarations, state migration onto :class:`AnalysisStateBase`, results
+ export splits, gates relocation, ``InputContract`` write-time gate.

Pages (in current order):

1. :class:`SpecimenSelectionPage` — pick a specimen (or no-specimen
   for elastic). Pathway is inferred from this choice.
2. :class:`RawDataPage` — load oscilloscope CSV + map columns.
3. :class:`EquipmentPage` — configure bars, gauges, DAQ, pulse shaper.
4. :class:`PulseDetectionPage` — auto-detect incident / transmitted /
   reflected pulse windows.
5. :class:`SegmentationPage` — extract and centre segmented pulses.
6. :class:`AlignmentPage` — multi-criterion pulse alignment.
7. :class:`ResultsPage` — stress-strain calculation + science-trust-
   card metrics.
8. :class:`TukeyWindowPage` — optional ML-friendly window pre-pass.
9. :class:`ExportPage` — SHACL-validate and write TTL.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — target test class for the export TTL
- ``dyn:Specimen`` — selected via :class:`SpecimenSelectionPage`
- ``dyn:hasTestType`` ``dyn:ElasticTest`` — distinguishes elastic
  bar-on-bar calibration from material tests (no specimen, generates
  ``dyn:GaugeCalibrationCertificate``)
- ``dyn:ScienceTrustCard`` + ``dqv:QualityMeasurement`` — DQV trust
  card written by the results page
- ``qudt:QuantityValue`` — every measurement on the test instance

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared` — foundation primitives
  (the eventual migration target)
- :mod:`dynamat.mechanical.shpb.core` — signal-processing pipeline
  consumed by the analysis pages
- :mod:`dynamat.ontology.shapes.shpb_compression_shapes` — SHACL
  shapes the export page validates against
"""

from .shpb_analysis_wizard import SHPBAnalysisWizard
from .state.analysis_state import SHPBAnalysisState

__all__ = [
    "SHPBAnalysisWizard",
    "SHPBAnalysisState",
]
