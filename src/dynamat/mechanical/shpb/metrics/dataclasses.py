"""Core dataclasses for the SHPB contextual validity metrics system.

Role
----
Hosts the three plain-data carriers shared by every consumer of
``evaluate_all`` / ``evaluate_elastic`` — the single-metric record
(:class:`MetricValue`), the science-window descriptor
(:class:`ScienceWindow`), and the full per-test result aggregate
(:class:`MetricsResult`).  All three are computation-layer types: no
RDF, no Qt, no I/O.  The DQV serialisation lives one layer up in
``metrics.bridge.metrics_result_to_form_data``.

Ontology Terms
--------------
None directly — these dataclasses are the *upstream* of the DQV
mapping.  The bridge layer maps ``MetricValue`` instances onto
``dqv:QualityMeasurement`` BNodes (``MetricValue.window`` onto their
``dyn:hasStartIndex`` / ``dyn:hasEndIndex``) and ``ScienceWindow.start_idx`` /
``end_idx`` onto ``dyn:hasScienceWindowStart`` /
``dyn:hasScienceWindowEnd`` scalars on the trust card.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.metrics.evaluator` — produces these
  dataclasses, one ``MetricsResult`` per ``evaluate_all`` /
  ``evaluate_elastic`` call.
- :mod:`dynamat.mechanical.shpb.metrics.bridge` — converts
  ``MetricsResult`` to DQV form-data for the InstanceWriter.
- :mod:`dynamat.mechanical.shpb.metrics.thresholds` — every
  ``MetricValue.assessment`` / ``MetricValue.tier`` pair is sourced from
  the :class:`~thresholds.Assessment` NamedTuple returned by an
  ``assess_*`` function.

Public API
----------
- :class:`MetricValue`
- :class:`MetricsResult`
- :class:`ScienceWindow`
"""

from dataclasses import dataclass


@dataclass
class MetricValue:
    """Single contextual-validity metric result.

    Carries everything the trust-card UI and the DQV serialiser need
    to render or persist one metric: numeric value + unit, semantic
    assessment label + display tier, the originating stage, optional
    propagated uncertainty, and a free-form ``context`` dict for
    metric-specific extras (per-channel breakdowns, intermediate
    integrals, etc.).

    Parameters
    ----------
    name : str
        Short metric identifier (e.g. ``"FBC_Plateau"``, ``"SCD"``).
        Maps onto a ``dyn:Metric_<name>`` individual at DQV-write time.
    value : float
        Computed numeric value.  Always finite for non-skipped metrics;
        ``float('nan')`` is reserved for skipped slots.
    unit : str or None
        QUDT unit URI (e.g. ``"unit:K"``, ``"unit:DeciB"``,
        ``"unit:SEC"``) for dimensional metrics, or ``None`` for
        dimensionless ones.
    assessment : str
        Semantic outcome label (``"HighTrust"``, ``"BarrelingDetected"``,
        …).  Sourced from :class:`thresholds.Assessment.label`.
    stage : int
        Stage index in the 0–7 evaluation pipeline.
    category : str
        Domain grouping (e.g. ``"SignalQuality"``,
        ``"StructuralEquilibrium"``, ``"DerivedSeriesQuality"``).  Drives
        UI panel placement on the trust card.
    tier : str, optional
        Display tier — one of ``"Pass"`` / ``"Acceptable"`` /
        ``"Failed"`` / ``"Critical"`` / ``"Informational"`` /
        ``"Skipped"``.  Sourced from :class:`thresholds.Assessment.tier`.
    uncertainty : float or None, optional
        Propagated absolute uncertainty in the same unit as ``value``.
    context : dict or None, optional
        Free-form metric-specific dict (per-channel FSR, intermediate
        integrals, onset indices, …).
    skipped : bool, optional
        ``True`` when a dependency was missing or invalid.  Skipped
        metrics carry ``value=NaN`` and ``skip_reason`` set.
    skip_reason : str or None, optional
        Human-readable reason populated when ``skipped=True``.
    window : tuple of (int, int) or None, optional
        The samples the value was computed from, as a half-open range
        ``(start, end)``: the first sample read and one past the last.
        The indices count on the metric's index space, which its
        ``dyn:Metric_<name>`` individual declares (``dyn:hasIndexSpace``):
        the raw record or the aligned segment.  ``None`` for a metric
        computed from no signal (dimensions, catalog values).  Set by the
        evaluator from the range it passes, and written as
        ``dyn:hasStartIndex`` / ``dyn:hasEndIndex`` on the measurement.
    """

    name: str
    value: float
    unit: str | None
    assessment: str
    stage: int
    category: str
    tier: str = ""
    uncertainty: float | None = None
    context: dict | None = None
    skipped: bool = False
    skip_reason: str | None = None
    window: tuple[int, int] | None = None


@dataclass
class ScienceWindow:
    """The 15 %–85 % pulse-duration window used by Stage 4 metrics.

    The window indices are absolute positions into the time-aligned
    pulse arrays (incident / reflected / transmitted / 1-wave +
    3-wave stress + strain rate).  The fractions are stored alongside
    so consumers can introspect the window without re-reading the
    constants from :mod:`science_window`.

    Parameters
    ----------
    start_idx : int
        First sample index of the window.
    end_idx : int
        One past the last sample index of the window (Python-style).
    low_fraction : float
        Window start as a fraction of pulse duration (default 0.15).
    high_fraction : float
        Window end as a fraction of pulse duration (default 0.85).
    """

    start_idx: int
    end_idx: int
    low_fraction: float
    high_fraction: float


@dataclass
class MetricsResult:
    """Complete contextual-validity evaluation for one SHPB test.

    Returned by both :func:`~evaluator.evaluate_all` (full pipeline,
    Stages 0-7) and :func:`~evaluator.evaluate_elastic` (reduced
    pipeline for elastic bar-to-bar tests: Stages 0, 1, 2 and 6 in
    part).  The bridge layer converts
    this into DQV form-data for serialisation under the trust-card
    individual.

    Parameters
    ----------
    metrics : dict of str → MetricValue
        Per-metric results keyed by short name.  Skipped metrics are
        present with ``skipped=True``.
    critical_failure : bool
        ``True`` when Stage 0 (clipping or pulse-overlap) tripped — all
        signal-derived stages are then skipped.  Shown on screen, never
        written to the record.
    science_window : ScienceWindow or None
        Computed between Stage 3 and Stage 4 when no critical failure
        is present, ``None`` otherwise.
    evaluation_stages_completed : int
        Number of stages attempted: 8 (Stages 0-7) on a specimen test,
        3 on an elastic one.
    """

    metrics: dict
    critical_failure: bool
    science_window: ScienceWindow | None
    evaluation_stages_completed: int
