"""Core SHPB signal processing pipeline.

Role
----
The numerical core of the SHPB analysis pipeline.  Takes raw
oscilloscope gauge traces and produces stress-strain curves with
propagated uncertainties — every piece of formula logic lives here,
free of RDF / Qt / I/O coupling.  Downstream layers
(:mod:`dynamat.mechanical.shpb.io`,
:mod:`dynamat.mechanical.shpb.metrics`, the SHPB wizard pages) are
thin orchestrators around the four classes exposed here:

1. :class:`PulseDetector` — matched-filter detection + segmentation
   (raw gauge trace → centred pulse window).
2. :class:`TukeyWindow` — tapered-cosine weights for ML/FFT prep.
3. :class:`PulseAligner` — equilibrium-driven shift optimisation
   (3-pulse for specimen tests, 2-pulse for elastic calibration).
4. :class:`StressStrainCalculator` — 1-wave + 3-wave Kolsky
   relations with internalised uncertainty propagation; produces
   every derived series (engineering + true stress / strain / rate,
   bar quantities, energy / power / hardening, instantaneous
   geometry, optional Tier-2 thermal).

Plus :class:`PulseCharacteristics` (theoretical pulse properties
from striker geometry + bar material) and the standalone
:func:`calculate_measured_wave_speed` (gauge-calibration helper)
exposed via the ``pulse_characteristics`` module, and
``stress_strain.gauge_conversion_factor`` (the volts-to-strain factor).

The :mod:`~dynamat.mechanical.shpb.core.decision_rules` module (not
re-exported) holds the headless decision rules validated on 95
operator-revised analyses: anchored window detection with its fallback
ladder, the segment-length ladder, the T / R estimators and the
verdicts of checks S, U and E, each returning its decision, evidence
and asks.  Its T estimate (``t_estimate``) and equilibrium timing
(``EquilibriumTiming``) are terms of :class:`PulseAligner`'s fitness,
``align_v2``'s pair centres the headless search box, and the S / U / E
verdicts and ``anchored_windows`` are acceptance checks; the window,
segment-length and session rules are not wired.

The module-level :data:`SHPB_PROVENANCE_RULES` constant from
``stress_strain`` is re-exported here as the canonical chain-of-
derivation table for every output of
:meth:`StressStrainCalculator.calculate`, alongside the
:class:`ProvenanceRule` dataclass and :func:`walk_to_pulses` helper.
The SHPB I/O layer (``results_graph_builder``) consumes them
directly when assembling ``dyn:derivedFrom`` and
``qudt:relativeStandardUncertainty`` triples on processed
``dyn:DataSeries`` instances.

Ontology Terms
--------------
None directly read or written by this package.  Detection /
alignment / pulse-characteristic parameters are stored on
``dyn:PulseDetectionParams`` / ``dyn:AlignmentParams`` /
``dyn:SegmentationParams`` instances by the wizard pages, and
calculator outputs map onto ``dyn:SeriesType`` individuals via
:func:`dynamat.mechanical.shpb.io.series_config.get_series_metadata`
— this layer never resolves any of those URIs itself.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io` — bridges this layer to the
  RDF data model (``calculator_builder`` for the SI round-trip,
  ``results_graph_builder`` for ``dyn:DataSeries`` assembly,
  ``series_config`` for series-type metadata, ``specimen_loader``
  for catalog reads).
- :mod:`dynamat.mechanical.shpb.metrics` — consumes calculator
  output (including the ``relative_uncertainty_*`` scalars) to
  compute DQV trust-card metrics; ``thresholds.py`` is also the
  canonical home of :data:`TAYLOR_QUINNEY_BETA` (imported by
  :class:`StressStrainCalculator` as the Taylor-Quinney
  coefficient default).
- :mod:`dynamat.gui.widgets.analysis.shpb.pages` — wizard pages
  that drive every class in this package.
- :mod:`dynamat.ontology.rules.calculation_engine` — wraps
  :class:`PulseCharacteristics` for the dependency-driven pulse
  calc methods exposed to the wizard.

Public API
----------
- :class:`PulseDetector`
- :class:`PulseAligner`
- :class:`PulseCharacteristics`
- :class:`PulseCharacteristicsResult`
- :class:`StressStrainCalculator`
- :class:`TukeyWindow`
- :class:`ProvenanceRule`
- :data:`SHPB_PROVENANCE_RULES`
- :func:`walk_to_pulses`

References
----------
Gray, G. T. (2000). Classic Split-Hopkinson Pressure Bar Testing.
ASM Handbook, Vol. 8: Mechanical Testing and Evaluation.

Kolsky, H. (1949). An Investigation of the Mechanical Properties of
Materials at very High Rates of Loading. Proceedings of the Physical
Society. Section B, 62(11), 676.

Chen, W. W., & Song, B. (2011). Split Hopkinson (Kolsky) Bar: Design,
Testing and Applications. Springer.
"""

from .pulse_alignment import PulseAligner
from .pulse_characteristics import (
    PulseCharacteristics,
    PulseCharacteristicsResult,
)
from .pulse_windows import PulseDetector
from .stress_strain import (
    SHPB_PROVENANCE_RULES,
    ProvenanceRule,
    StressStrainCalculator,
    walk_to_pulses,
)
from .tukey_window import TukeyWindow

__all__ = [
    'PulseDetector',
    'PulseAligner',
    'PulseCharacteristics',
    'PulseCharacteristicsResult',
    'StressStrainCalculator',
    'TukeyWindow',
    'ProvenanceRule',
    'SHPB_PROVENANCE_RULES',
    'walk_to_pulses',
]
