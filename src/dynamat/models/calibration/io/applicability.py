"""The ranges a parameter card applies over: written off its dataset, read back, checked.

Every producer of a card (the fit writer, the PINN ensemble runner and the
calibration wizard, the in-place rewrites included) builds its
``applicability`` payload here, and
:meth:`~dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter._write_applicability_condition`
writes it.  Each condition names the property that says what the range is of:
strain and T* are both dimensionless, so the corridor node alone does not.

A stored card's ranges are read back here (:func:`read_ranges`, which
fills ``CalibrationRunSummary.applicability``), and every consumer checks
what it asks of a card with the rule below: a history (a planned shot, a
recorded test, a simulation's boundary signal) with :func:`check_history`,
one value (a prediction grid's edge, before the card is written: against
the dataset's ranges, which it will state) with :func:`check_value`, and
the tests a calibration trains on against the span its bounds card was
derived over with :func:`check_span`.  A check only warns; nothing is
refused.

Ontology Terms
--------------
Names, for the writer, and reads, for the consumers:

- ``dyn:hasApplicableStrainRange`` / ``dyn:hasApplicableStrainRateRange`` /
  ``dyn:hasApplicableTstarRange`` (sub-properties of
  ``dyn:hasApplicabilityCondition``).
- ``qkdv:DimensionlessRatio`` / ``qkdv:StrainRate`` and ``unit:UNITLESS`` /
  ``unit:PER-SEC``: each property's declared quantity kind and unit.
- ``qudt:lowerBound`` / ``qudt:upperBound``: the corridor read back.

Related Modules
---------------
The consumers:

- :mod:`dynamat.mechanical.shpb.planning.shot` — ``history_warnings``, the
  history check over the calibration loader's window (Shot Predictor:
  plans and recorded tests).
- :mod:`dynamat.mechanical.shpb.sim.applicability` — the FEA deck's
  boundary signal, through the same history check.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.bounds_span`
  — the bounds-card span before training.
- ``strength_model_calibration.pages.forward_predictions_page`` — the
  forward grid's end rates and T0.

Public API
----------
- :class:`ApplicabilityCondition`
- :func:`applicability_conditions`
- :class:`ApplicabilityRanges`, :func:`read_ranges`
- :class:`RangeWarning`, :func:`check_history`, :func:`check_value`,
  :func:`check_span`

Notes
-----
**The tolerance.**  A value is out of a range only when it lies beyond it
by more than :data:`_EDGE_MARGIN` of the range's width; the strain rate is
measured in log10, the scale it spans.  The SS316 cards' 218-4743 /s
range warns below about 160 /s and above about 6450 /s.  A history warns
only when more than :data:`_SHARE_THRESHOLD` of its samples in the loading
window are out, so the ramp into a pulse or one spike does not.  A dataset
narrower than a bounds card's span never warns: leaving a test out only
narrows it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

import numpy as np
from rdflib import Graph, Literal as RDFLiteral, Namespace, URIRef

if TYPE_CHECKING:
    from dynamat.ontology.query.calibration_experiment_loader import CalibrationDataset

_DYN = Namespace("https://dynamat.utep.edu/ontology#")
_QUDT = Namespace("http://qudt.org/schema/qudt/")

#: Dataset attribute -> the property, quantity kind and unit of its range.
_RANGES: tuple[tuple[str, str, str, str], ...] = (
    ("strain_range", "dyn:hasApplicableStrainRange", "qkdv:DimensionlessRatio", "unit:UNITLESS"),
    ("strain_rate_range", "dyn:hasApplicableStrainRateRange", "qkdv:StrainRate", "unit:PER-SEC"),
    ("T_star_range", "dyn:hasApplicableTstarRange", "qkdv:DimensionlessRatio", "unit:UNITLESS"),
)

#: How far past a range a value may lie and still count as in it, as a share
#: of the range's width (of its log10 width for the strain rate): a test or a
#: shot a little beyond the ones a card was trained on does not warn.
_EDGE_MARGIN = 0.10
#: Share of a history's samples in the loading window that may lie out of
#: range before the history warns: the ramp into a pulse does not.
_SHARE_THRESHOLD = 0.05

Quantity = Literal["strain", "strain_rate", "tstar"]

#: Quantity -> the property of its range, its name in a list, its unit in
#: a sentence, and whether it is measured in log10.
_QUANTITIES: dict[str, tuple[str, str, str, bool]] = {
    "strain": ("hasApplicableStrainRange", "strain", "", False),
    "strain_rate": ("hasApplicableStrainRateRange", "strain rate", " /s", True),
    "tstar": ("hasApplicableTstarRange", "T*", "", False),
}
#: Quantity -> its name as the subject of a sentence.
_SUBJECTS: dict[str, str] = {"strain": "the strain", "strain_rate": "the strain rate", "tstar": "T*"}


class ApplicabilityCondition(TypedDict):
    """One range of a card's ``applicability`` payload; URIs are prefixed."""

    property: str
    quantity_kind: str
    lower: float
    upper: float
    unit: str


def applicability_conditions(dataset: "CalibrationDataset | None") -> list[ApplicabilityCondition]:
    """
    The strain, strain-rate and T* ranges of *dataset*, in that order.

    Parameters
    ----------
    dataset : CalibrationDataset or None
        The tests a card is calibrated on.  ``None``, or a dataset without
        one of the three ranges, gives no condition for it.

    Returns
    -------
    list of ApplicabilityCondition
    """
    conditions: list[ApplicabilityCondition] = []
    for attribute, prop, quantity_kind, unit in _RANGES:
        span = getattr(dataset, attribute, None)
        if span is not None:
            conditions.append({"property": prop, "quantity_kind": quantity_kind,
                               "lower": span[0], "upper": span[1], "unit": unit})
    return conditions


@dataclass(frozen=True)
class ApplicabilityRanges:
    """The strain, strain-rate (1/s) and T* ranges a card applies over.

    Also the span a bounds card was derived over, or a dataset's, for
    :func:`check_span`.  A range the card does not state is ``None``.
    """

    strain: tuple[float, float] | None = None
    strain_rate: tuple[float, float] | None = None
    tstar: tuple[float, float] | None = None

    def __bool__(self) -> bool:
        return any(r is not None for r in (self.strain, self.strain_rate, self.tstar))

    def describe(self) -> str:
        """The ranges stated, as a line for a user or a deck comment."""
        parts = []
        for quantity, (_prop, label, unit, _log) in _QUANTITIES.items():
            span = getattr(self, quantity)
            if span is not None:
                parts.append(f"{label} {span[0]:.4g}-{span[1]:.4g}{unit}")
        return ", ".join(parts)


def read_ranges(graph: Graph, card: URIRef | str) -> ApplicabilityRanges:
    """
    Read the ranges a parameter card states.

    Parameters
    ----------
    graph : rdflib.Graph
        The parsed card.
    card : rdflib.URIRef or str
        The card individual.

    Returns
    -------
    ApplicabilityRanges
        Falsy when the card states none (cards written before 2026-12-22).
    """
    card = URIRef(card)
    found: dict[str, tuple[float, float]] = {}
    for quantity, (prop, _label, _unit, _log) in _QUANTITIES.items():
        for node in graph.objects(card, _DYN[prop]):
            lower = graph.value(node, _QUDT.lowerBound)
            upper = graph.value(node, _QUDT.upperBound)
            if isinstance(lower, RDFLiteral) and isinstance(upper, RDFLiteral):
                found[quantity] = (float(lower), float(upper))
                break
    return ApplicabilityRanges(**found)


@dataclass(frozen=True)
class RangeWarning:
    """A value, a history or a span out of a range, as a sentence (``str()``).

    Attributes
    ----------
    quantity : {"strain", "strain_rate", "tstar"}
        What is out.
    lower, upper : float
        The range it is out of.
    value : float
        The value farthest out (a history's extreme, a span's edge).
    kind : {"value", "history", "span"}
        What was checked: one value, a history, or a dataset's span against
        the span a bounds card was derived over.
    share : float or None
        For a history, the share of its samples in the window that are out.
    """

    quantity: Quantity
    lower: float
    upper: float
    value: float
    kind: Literal["value", "history", "span"] = "value"
    share: float | None = None

    def __str__(self) -> str:
        _prop, label, unit, _log = _QUANTITIES[self.quantity]
        subject = _SUBJECTS[self.quantity]
        side = "above" if self.value > self.upper else "below"
        span = f"{self.lower:.4g}-{self.upper:.4g}{unit}"
        if self.kind == "span":
            return (f"The tests' {label} reaches {self.value:.4g}{unit}, {side} the "
                    f"{span} the bounds card was derived over.")
        if self.kind == "history":
            text = (f"{subject} reaches {self.value:.4g}{unit} on {self.share:.0%} of "
                    f"the loading window, {side} the card's range of {span}.")
        else:
            text = f"{subject} {self.value:.4g}{unit} is {side} the card's range of {span}."
        return text[0].upper() + text[1:]


def _edges(quantity: str, lower: float, upper: float) -> tuple[float, float]:
    """The range widened by :data:`_EDGE_MARGIN` of its width (log10 for the rate)."""
    log = _QUANTITIES[quantity][3]
    if log and lower > 0.0 and upper > 0.0:
        lo, hi = math.log10(lower), math.log10(upper)
        pad = _EDGE_MARGIN * (hi - lo)
        return 10.0 ** (lo - pad), 10.0 ** (hi + pad)
    pad = _EDGE_MARGIN * (upper - lower)
    return lower - pad, upper + pad


def check_value(
    ranges: ApplicabilityRanges, quantity: Quantity, value: float,
) -> RangeWarning | None:
    """
    Check one value against a card's range of *quantity*.

    Parameters
    ----------
    ranges : ApplicabilityRanges
        The card's ranges.
    quantity : {"strain", "strain_rate", "tstar"}
        What *value* is.
    value : float
        Strain, strain rate in 1/s, or T*.

    Returns
    -------
    RangeWarning or None
        ``None`` when the value is in range, within the margin, or the card
        states no range of *quantity*.
    """
    span = getattr(ranges, quantity)
    if span is None:
        return None
    lo, hi = _edges(quantity, *span)
    if lo <= value <= hi:
        return None
    return RangeWarning(quantity, span[0], span[1], float(value))


def check_history(
    ranges: ApplicabilityRanges,
    *,
    strain: Sequence[float] | np.ndarray | None = None,
    strain_rate: Sequence[float] | np.ndarray | None = None,
    tstar: Sequence[float] | np.ndarray | None = None,
    window: np.ndarray | None = None,
) -> list[RangeWarning]:
    """
    Check a specimen's history against a card's ranges.

    Parameters
    ----------
    ranges : ApplicabilityRanges
        The card's ranges.
    strain, strain_rate, tstar : array-like, optional
        The history, on one time base; a quantity left out is not checked.
        Strain rate in 1/s; its magnitude is checked, and its zero samples
        are left out, as they are when a card's range is measured.
    window : numpy.ndarray of bool, optional
        The samples to check (the loading window, as the calibration loader
        detects it: :meth:`~dynamat.ontology.query.calibration_experiment_loader.CalibrationExperimentLoader.detect_loading_window`).
        Default: all of them.

    Returns
    -------
    list of RangeWarning
        One per quantity of which more than :data:`_SHARE_THRESHOLD` of the
        samples lie out of range by more than the margin.
    """
    found: list[RangeWarning] = []
    for quantity, history in (("strain", strain), ("strain_rate", strain_rate), ("tstar", tstar)):
        span = getattr(ranges, quantity)
        if span is None or history is None:
            continue
        x = np.asarray(history, dtype=np.float64)
        if window is not None:
            x = x[np.asarray(window, dtype=bool)]
        if quantity == "strain_rate":
            x = np.abs(x)
            x = x[x > 0.0]
        x = x[np.isfinite(x)]
        if not x.size:
            continue
        lo, hi = _edges(quantity, *span)
        below, above = x < lo, x > hi
        share = float(np.count_nonzero(below | above)) / x.size
        if share <= _SHARE_THRESHOLD:
            continue
        value = x[above].max() if np.count_nonzero(above) >= np.count_nonzero(below) else x[below].min()
        found.append(RangeWarning(quantity, span[0], span[1], float(value), "history", share))
    return found


def check_span(card: ApplicabilityRanges, dataset: ApplicabilityRanges) -> list[RangeWarning]:
    """
    Check a dataset's span against the span a bounds card was derived over.

    Parameters
    ----------
    card : ApplicabilityRanges
        The bounds card's derivation span (``dyn:hasDerivation*Range``).
    dataset : ApplicabilityRanges
        The span of the tests now selected, measured as the Bounds
        Derivation Tool measures it
        (:meth:`~dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset.suggested_input_domain`).

    Returns
    -------
    list of RangeWarning
        One per edge of the dataset beyond the card's span by more than
        the margin.  A narrower dataset gives none.
    """
    found: list[RangeWarning] = []
    for quantity in _QUANTITIES:
        span, data = getattr(card, quantity), getattr(dataset, quantity)
        if span is None or data is None:
            continue
        lo, hi = _edges(quantity, *span)
        for edge in data:
            if not lo <= edge <= hi:
                found.append(RangeWarning(quantity, span[0], span[1], float(edge), "span"))
    return found
