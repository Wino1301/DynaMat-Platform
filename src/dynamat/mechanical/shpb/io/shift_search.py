"""
The shift search on an SHPB test record: what it searched, what it chose, both ways through RDF.

Role
----
The pulse-alignment shift search
(:func:`dynamat.mechanical.shpb.pipeline.search_shifts`) leaves three
things on a test record (since 2026-10-16):

- **inputs** on ``dyn:AlignmentParams`` (the wizard's alignment form):
  the fitness weights, k-linear, the t = 0 threshold, the centred segment
  length, and the requested pass-1 box, ``dyn:hasTransmittedShift`` /
  ``dyn:hasReflectedShift`` as ``dyn:BoundsQuantityValue`` corridors,
  with the region it came from (``dyn:hasShiftSearchRegion``);
- **the search** as a ``dyn:ShiftSearchActivity`` (``prov:used`` the
  inputs): its method, the differential-evolution settings, whether the
  box was widened, its passes (``dyn:ShiftSearchPass``: box, first seed,
  run count, per-axis median with its spread, agreeing runs) and the run
  it chose (``dyn:ShiftSearchRun``: seed, shifts, fitness).  The last
  pass's box and the chosen run's seed replay the choice with one seeded
  search;
- **results** on the test: ``dyn:hasTransmittedShift`` /
  ``dyn:hasReflectedShift`` as unitless ``qudt:QuantityValue`` (sample
  counts), ``dc:source "Computed"`` with ``prov:wasGeneratedBy`` the
  search and the last pass's spread as ``qudt:standardUncertainty``, or
  ``dc:source "User"`` per shift for a shift set by hand (no search
  evidence); and ``dyn:hasFrontIndex``.

In memory the inputs stay in the alignment form-data dict (the box as a
bounds dict, :func:`box_dict`; a shift set by hand is a pinned box,
lower = upper, which a corridor cannot store, so the writer stores it
only as a ``"User"`` result and the reader pins the box again), and the
search and results are a :class:`ShiftSearch` (``state.shift_search``).
This module is the one place both directions live:
:func:`from_ensemble` builds the record from a search,
:func:`add_alignment_triples` writes it (the test-record writer, the
wizard's and the headless service's), :func:`read_box` and
:func:`read_shift_search` read it back (the wizard's loader, the
headless service's edit path).

Records written before 2026-10-16 keep the old flat schema until they are
re-analysed: the shifts, the box (the chosen member's pass box for a
record the ensemble aligned), the seed and one shift source on
``dyn:AlignmentParams``.  The readers read it (:attr:`ShiftSearch.legacy`);
the writer never writes it.

Ontology Terms
--------------
- ``dyn:AlignmentParams`` / ``dyn:hasAlignmentParams`` -- the inputs node
- ``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift`` -- box
  (``dyn:BoundsQuantityValue``) on the inputs and passes, value
  (``qudt:QuantityValue``, ``unit:UNITLESS``, ``qkdv:Dimensionless``) on
  the test and the chosen run
- ``dyn:hasShiftSearchRegion`` -- ``dyn:ToeSearchRegion`` /
  ``dyn:GeometricSearchRegion`` / ``dyn:GivenSearchRegion``
- ``dyn:ShiftSearchActivity`` / ``dyn:hasShiftSearch`` /
  ``dyn:hasShiftSearchMethod`` (``dyn:SeededDEEnsemble`` /
  ``dyn:SingleSeededSearch``) / ``dyn:hasPopulationSize`` /
  ``dyn:hasAgreementTolerance`` / ``dyn:hasRunsPerPass`` /
  ``dyn:isBoxWidened`` / ``dyn:hasShiftSearchPass`` /
  ``dyn:hasChosenShiftRun`` / ``prov:used``
- ``dyn:ShiftSearchPass`` / ``dyn:hasPassNumber`` / ``dyn:hasFirstSeed``
  / ``dyn:hasRunCount`` / ``dyn:hasTransmittedShiftMedian`` /
  ``dyn:hasReflectedShiftMedian`` / ``dyn:hasAgreeingRunCount``
- ``dyn:ShiftSearchRun`` / ``dyn:hasSeed`` / ``dyn:hasFitnessValue`` /
  ``dyn:inShiftSearchPass``
- ``dyn:hasFrontIndex`` -- the t = 0 sample, on the test
- ``dc:source`` / ``prov:wasGeneratedBy`` -- result provenance (H9)
- deprecated, read only: ``dyn:hasTransmittedShiftValue`` /
  ``dyn:hasReflectedShiftValue`` / ``dyn:hasTransmittedSearchMin`` /
  ``dyn:hasTransmittedSearchMax`` / ``dyn:hasReflectedSearchMin`` /
  ``dyn:hasReflectedSearchMax`` / ``dyn:hasAlignmentSeed`` /
  ``dyn:hasShiftSource``

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.pipeline` -- runs the search, keeps
  :class:`ShiftSearch` on the state, decides replay vs search
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- writes the record
- :mod:`dynamat.mechanical.shpb.io.ttl_loader` -- the wizard's reader
- :mod:`dynamat.services.shpb_tests` -- the headless service's reader
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` -- the search, its
  constants (:data:`DE_POPSIZE`, :data:`MEMBER_AGREEMENT_SAMPLES`,
  :data:`ENSEMBLE_PASS1_RUNS`)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD

if TYPE_CHECKING:
    from ..core.pulse_alignment import EnsembleAlignment

logger = logging.getLogger(__name__)

DYN_NS = "https://dynamat.utep.edu/ontology#"
_PROV_NS = "http://www.w3.org/ns/prov#"
_DC_SOURCE = URIRef("http://purl.org/dc/terms/source")

#: Box / value properties of the two shifts (property-URI form-data keys).
TRANSMITTED_SHIFT = f"{DYN_NS}hasTransmittedShift"
REFLECTED_SHIFT = f"{DYN_NS}hasReflectedShift"
SHIFT_PROPERTIES: dict[str, str] = {"transmitted": TRANSMITTED_SHIFT, "reflected": REFLECTED_SHIFT}
#: Where the requested box came from (form-data key on the alignment form).
SHIFT_SEARCH_REGION = f"{DYN_NS}hasShiftSearchRegion"
FRONT_INDEX = f"{DYN_NS}hasFrontIndex"

#: ``search_region`` word of the headless service -> its ``dyn:ShiftSearchRegion`` individual.
REGION_INDIVIDUALS: dict[str, str] = {
    "toe": f"{DYN_NS}ToeSearchRegion",
    "geometric": f"{DYN_NS}GeometricSearchRegion",
    "given": f"{DYN_NS}GivenSearchRegion",
}
#: The two ``dyn:ShiftSearchMethod`` individuals (local names).
ENSEMBLE_METHOD = "SeededDEEnsemble"
SINGLE_METHOD = "SingleSeededSearch"

UNITLESS = "unit:UNITLESS"
DIMENSIONLESS = "qkdv:Dimensionless"
_UNITLESS_IRI = URIRef("http://qudt.org/vocab/unit/UNITLESS")
_DIMENSIONLESS_IRI = URIRef("http://qudt.org/vocab/quantitykind/Dimensionless")

#: Deprecated ``dyn:AlignmentParams`` properties of records written before
#: 2026-10-16: read here, never written; the readers drop them from the inputs.
LEGACY_BOX_PROPERTIES: dict[str, tuple[str, str]] = {
    "transmitted": ("hasTransmittedSearchMin", "hasTransmittedSearchMax"),
    "reflected": ("hasReflectedSearchMin", "hasReflectedSearchMax"),
}
LEGACY_ALIGNMENT_PROPERTIES = frozenset(f"{DYN_NS}{p}" for p in (
    "hasTransmittedSearchMin", "hasTransmittedSearchMax", "hasReflectedSearchMin", "hasReflectedSearchMax",
    "hasTransmittedShiftValue", "hasReflectedShiftValue", "hasAlignmentSeed", "hasShiftSource", "hasFrontIndex",
))
#: Alignment-node properties that are not plain form inputs (the box, its
#: region, and every legacy output): the readers set them through this module.
NON_INPUT_ALIGNMENT_PROPERTIES = LEGACY_ALIGNMENT_PROPERTIES | {TRANSMITTED_SHIFT, REFLECTED_SHIFT, SHIFT_SEARCH_REGION}

_D = {name: URIRef(DYN_NS + name) for name in (
    "AlignmentParams", "hasAlignmentParams", "hasTransmittedShift", "hasReflectedShift", "hasShiftSearchRegion",
    "hasFrontIndex", "ShiftSearchActivity", "hasShiftSearch", "hasShiftSearchMethod", "ShiftSearchMethod",
    "ShiftSearchRegion", "hasPopulationSize", "hasAgreementTolerance", "hasRunsPerPass", "isBoxWidened",
    "hasShiftSearchPass", "hasChosenShiftRun", "ShiftSearchPass", "hasPassNumber", "hasFirstSeed", "hasRunCount",
    "hasTransmittedShiftMedian", "hasReflectedShiftMedian", "hasAgreeingRunCount", "ShiftSearchRun", "hasSeed",
    "hasFitnessValue", "inShiftSearchPass", "hasTransmittedShiftValue", "hasReflectedShiftValue",
    "hasAlignmentSeed", "hasShiftSource",
)}
_PROV_USED = URIRef(_PROV_NS + "used")


# ============================================================================
# Records
# ============================================================================

@dataclass(frozen=True)
class SearchPassRecord:
    """
    One pass of a shift search, as the record keeps it (no per-run shifts).

    Attributes
    ----------
    bounds_t, bounds_r : tuple of (int, int) or None
        The box the pass searched per shift; ``None`` for a shift it did
        not search (set by hand, or the reflected shift of an elastic test).
    first_seed : int
        Seed of the pass's first run (the runs take consecutive seeds).
    run_count : int
        Runs in the pass.
    median, spread : tuple of (float, float)
        Per-axis median of the runs' shifts and their standard deviation.
    agreeing : int
        Runs within the agreement tolerance of the chosen pair on every
        searched axis.
    """

    bounds_t: tuple[int, int] | None
    bounds_r: tuple[int, int] | None
    first_seed: int
    run_count: int
    median: tuple[float, float]
    spread: tuple[float, float]
    agreeing: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return {"bounds_t": _listed(self.bounds_t), "bounds_r": _listed(self.bounds_r),
                "first_seed": self.first_seed, "run_count": self.run_count,
                "median": list(self.median), "spread": list(self.spread), "agreeing": self.agreeing}


@dataclass(frozen=True)
class ShiftSearch:
    """
    The shifts an alignment applied, and the search that chose them.

    Attributes
    ----------
    shift_t, shift_r : int
        The applied shifts (samples; ``shift_r`` 0 on an elastic test).
    source_t, source_r : str
        ``"Computed"`` (searched) or ``"User"`` (set by hand), per shift.
    front_index : int or None
        The t = 0 sample of the aligned pulses.
    method : str or None
        ``"SeededDEEnsemble"`` / ``"SingleSeededSearch"``; ``None`` when
        nothing was searched (every shift set by hand) or for a legacy record.
    passes : tuple of SearchPassRecord
        In the order they ran (the last one holds the chosen run).
    seed : int or None
        The chosen run's seed (a legacy record's stored seed; ``None``:
        an unseeded legacy search).
    fitness : float or None
        The chosen run's fitness.
    widened : bool
        Pass 1's box was widened once.
    population_size, agreement_tolerance, runs_per_pass : int or None
        The method's settings (code constants at the time it ran).
    legacy : bool
        Read from a record written before 2026-10-16 (no search evidence).
    """

    shift_t: int
    shift_r: int
    source_t: str
    source_r: str
    front_index: int | None = None
    method: str | None = None
    passes: tuple[SearchPassRecord, ...] = ()
    seed: int | None = None
    fitness: float | None = None
    widened: bool = False
    population_size: int | None = None
    agreement_tolerance: int | None = None
    runs_per_pass: int | None = None
    legacy: bool = False

    @property
    def shifts(self) -> tuple[int, int]:
        """``(shift_t, shift_r)``."""
        return self.shift_t, self.shift_r

    @property
    def searched(self) -> bool:
        """A search chose at least one shift (the record carries its evidence)."""
        return self.method is not None

    @property
    def first_seed(self) -> int | None:
        """Pass 1's first seed: the search's seed input (a legacy record: its stored seed)."""
        return self.passes[0].first_seed if self.passes else self.seed

    def source(self, is_elastic: bool) -> str:
        """One word for the pair: ``"User"`` when every shift was set by hand, else ``"Computed"``."""
        from dynamat.ontology.types import COMPUTED_SOURCE, USER_SOURCE

        user = self.source_t == USER_SOURCE and (is_elastic or self.source_r == USER_SOURCE)
        return USER_SOURCE if user else COMPUTED_SOURCE

    def uncertainty(self, axis: str) -> float | None:
        """The last pass's spread on *axis* for an ensemble-chosen shift, else ``None``."""
        from dynamat.ontology.types import COMPUTED_SOURCE

        source = self.source_t if axis == "transmitted" else self.source_r
        if self.method != ENSEMBLE_METHOD or source != COMPUTED_SOURCE or not self.passes:
            return None
        last = self.passes[-1]
        if (last.bounds_t if axis == "transmitted" else last.bounds_r) is None:   # not searched
            return None
        return float(last.spread[0 if axis == "transmitted" else 1])

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return {"shifts": [self.shift_t, self.shift_r], "sources": [self.source_t, self.source_r],
                "front_index": self.front_index, "method": self.method, "seed": self.seed,
                "fitness": self.fitness, "widened": self.widened,
                "passes": [p.to_dict() for p in self.passes], "legacy": self.legacy}


def _listed(box: tuple[int, int] | None) -> list[int] | None:
    return None if box is None else [int(box[0]), int(box[1])]


# ============================================================================
# The box in form data
# ============================================================================

def box_dict(lower: int, upper: int) -> dict[str, Any]:
    """A requested search box as the alignment form data holds it (a bounds dict, unitless)."""
    from dynamat.ontology.query.quantity_helpers import BOUNDS_PATTERN

    return {"pattern": BOUNDS_PATTERN, "lower_bound": float(lower), "upper_bound": float(upper),
            "unit": UNITLESS, "quantity_kind": DIMENSIONLESS}


def box_of(form: dict[str, Any] | None, axis: str) -> tuple[int, int] | None:
    """``(lower, upper)`` of the box *form* requests for *axis* (``transmitted`` / ``reflected``), or ``None``.

    Reads the bounds dict under ``dyn:hasTransmittedShift`` /
    ``dyn:hasReflectedShift``; the bounds are integer sample counts held
    as floats, rounded back exactly.
    """
    value = (form or {}).get(SHIFT_PROPERTIES[axis])
    if not isinstance(value, dict):
        return None
    lower, upper = value.get("lower_bound"), value.get("upper_bound")
    if lower is None or upper is None:
        return None
    return int(round(float(lower))), int(round(float(upper)))


def region_word(form: dict[str, Any] | None) -> str | None:
    """The ``search_region`` word (``toe`` / ``geometric`` / ``given``) of *form*'s region, or ``None``."""
    value = str((form or {}).get(SHIFT_SEARCH_REGION) or "")
    return next((word for word, uri in REGION_INDIVIDUALS.items() if value in (uri, uri.rsplit("#", 1)[1],
                                                                               f"dyn:{uri.rsplit('#', 1)[1]}")),
                None)


# ============================================================================
# Building the record from a search
# ============================================================================

def from_ensemble(
    result: EnsembleAlignment, *, ensemble: bool, fitness: float | None, front_index: int | None,
    is_elastic: bool,
) -> ShiftSearch:
    """
    The record of a search :meth:`PulseAligner.align_ensemble` ran.

    A shift whose pass-1 box is pinned (lower = upper) was set by hand:
    ``"User"``, no box on any pass.  When no shift was searched the
    record has no method and no passes (results only).  The spreads and
    the fitness are kept at the precision the record stores them (6
    significant figures for an uncertainty,
    :func:`~dynamat.ontology.core.precision.round_significant`; an
    ``xsd:double``'s 7 for the fitness), so a record read back equals the
    one written.

    Parameters
    ----------
    result : EnsembleAlignment
        The search's result.
    ensemble : bool
        The two-pass ensemble ran (else one seeded search: a replay).
    fitness : float or None
        The chosen run's fitness (:meth:`PulseAligner.fitness`).
    front_index : int or None
        The t = 0 sample of the aligned pulses.
    is_elastic : bool
        A bar-on-bar test: one shift, the transmitted one.

    Returns
    -------
    ShiftSearch
    """
    from dynamat.ontology.core.precision import round_significant
    from dynamat.ontology.types import COMPUTED_SOURCE, USER_SOURCE

    from ..core.pulse_alignment import DE_POPSIZE, ENSEMBLE_PASS1_RUNS, MEMBER_AGREEMENT_SAMPLES

    first = result.passes[0]
    searched_t = first.bounds_t[0] != first.bounds_t[1]
    searched_r = not is_elastic and first.bounds_r[0] != first.bounds_r[1]
    source_t = COMPUTED_SOURCE if searched_t else USER_SOURCE
    # an elastic test has no reflected shift: its word follows the transmitted one
    sources = (source_t, source_t if is_elastic else COMPUTED_SOURCE if searched_r else USER_SOURCE)
    if not (searched_t or searched_r):
        return ShiftSearch(int(result.shift_t), int(result.shift_r), *sources, front_index=front_index)
    passes = tuple(
        SearchPassRecord(
            bounds_t=tuple(int(v) for v in p.bounds_t) if searched_t else None,
            bounds_r=tuple(int(v) for v in p.bounds_r) if searched_r else None,
            first_seed=int(p.seeds[0]), run_count=len(p.seeds),
            # an axis the pass did not search (pinned) holds the set value, spread 0
            median=(float(p.median[0]) if searched_t else float(result.shift_t),
                    float(p.median[1]) if searched_r else float(result.shift_r)),
            spread=(float(round_significant(float(p.spread[0]))) if searched_t else 0.0,
                    float(round_significant(float(p.spread[1]))) if searched_r else 0.0),
            agreeing=int(p.agreement(result.shifts)),
        )
        for p in result.passes
    )
    return ShiftSearch(
        int(result.shift_t), int(result.shift_r), *sources, front_index=front_index,
        method=ENSEMBLE_METHOD if ensemble else SINGLE_METHOD, passes=passes, seed=int(result.seed),
        fitness=None if fitness is None else float(f"{float(fitness):e}"), widened=bool(result.widened),
        population_size=DE_POPSIZE, agreement_tolerance=MEMBER_AGREEMENT_SAMPLES,
        runs_per_pass=ENSEMBLE_PASS1_RUNS if ensemble else 1,
    )


def replay_inputs(
    search: ShiftSearch, form: dict[str, Any] | None, *, is_elastic: bool,
) -> tuple[tuple[int, int], tuple[int, int], int | None]:
    """``(bounds_t, bounds_r, seed)`` of the one seeded search that replays *search*.

    The last pass's box and the chosen run's seed; a shift the search did
    not search (set by hand) is pinned to its value.  A legacy record
    replays on its stored box (*form*'s) and seed (``None``: unseeded,
    the caller's seed runs it).  An elastic test's reflected box is
    ``(0, 0)``.
    """
    if search.legacy or not search.passes:
        bounds_t = box_of(form, "transmitted") or (search.shift_t, search.shift_t)
        bounds_r = (0, 0) if is_elastic else (box_of(form, "reflected") or (search.shift_r, search.shift_r))
        return bounds_t, bounds_r, search.seed
    last = search.passes[-1]
    bounds_t = last.bounds_t or (search.shift_t, search.shift_t)
    bounds_r = (0, 0) if is_elastic else (last.bounds_r or (search.shift_r, search.shift_r))
    return bounds_t, bounds_r, search.seed


def with_front_index(search: ShiftSearch, front_index: int) -> ShiftSearch:
    """*search* with its front index replaced (a carried-forward replay)."""
    return replace(search, front_index=int(front_index))


# ============================================================================
# Writing
# ============================================================================

def add_alignment_triples(
    graph: Graph,
    *,
    test_node: URIRef,
    align_node: URIRef,
    form: dict[str, Any],
    search: ShiftSearch | None,
    is_elastic: bool,
    names: dict[str, URIRef],
    ontology_graph: Graph | None = None,
    ns_manager: Any = None,
) -> None:
    """
    Write the box, the search and the results of one alignment onto *graph*.

    The box per searched shift (a pinned box, a shift set by hand, is not
    a corridor: it is stored only as the ``"User"`` result) and its
    region on *align_node*; the results on *test_node* (a ``"Computed"``
    shift ``prov:wasGeneratedBy`` the search, or the test itself when it
    was re-applied without one: a legacy record's stored shift); the
    search, its passes and chosen run when a search chose a shift.  Object targets
    are typed for ``sh:class`` (type-only subjects; the writer strips
    them before saving).

    Parameters
    ----------
    graph : rdflib.Graph
        Receives the triples.
    test_node, align_node : rdflib.URIRef
        The test and its ``dyn:AlignmentParams``.
    form : dict
        The alignment form data (the box, the region).
    search : ShiftSearch or None
        The alignment's record; ``None`` writes the box only.
    is_elastic : bool
        No reflected shift.
    names : dict of str to rdflib.URIRef
        ``"activity"``, ``"run"`` and ``"pass"`` (a prefix: pass *n* is
        ``<pass>_<n>``) node URIs.
    ontology_graph, ns_manager : optional
        Passed to the quantity-value writers.
    """
    from dynamat.gui.parsers import rdf_core
    from dynamat.ontology.types import COMPUTED_SOURCE

    axes = ("transmitted",) if is_elastic else ("transmitted", "reflected")

    def corridor(node: URIRef, axis: str, box: tuple[int, int] | None) -> None:
        if box is None or box[0] >= box[1]:
            return
        prop = SHIFT_PROPERTIES[axis]
        bnode = rdf_core.create_bounds_quantity_value(graph, box_dict(*box), property_uri=prop,
                                                      ontology_graph=ontology_graph, ns_manager=ns_manager)
        graph.add((node, URIRef(prop), bnode))

    def value(node: URIRef, prop: str, number: float, *, uncertainty: float | None = None,
              source: str | None = None, activity: URIRef | None = None) -> None:
        qv: dict[str, Any] = {"value": float(number), "unit": UNITLESS, "quantity_kind": DIMENSIONLESS}
        if uncertainty is not None:
            qv["uncertainty"] = float(uncertainty)
        if source is not None:
            qv["source"] = source
        if activity is not None:
            qv["activity"] = str(activity)
        bnode = rdf_core.create_quantity_value(graph, qv, property_uri=prop,
                                               ontology_graph=ontology_graph, ns_manager=ns_manager)
        graph.add((node, URIRef(prop), bnode))

    for axis in axes:
        corridor(align_node, axis, box_of(form, axis))
    region = form.get(SHIFT_SEARCH_REGION)
    if region:
        region_uri = rdf_core.resolve_uri(str(region), ns_manager)
        graph.add((align_node, _D["hasShiftSearchRegion"], region_uri))
        graph.add((region_uri, RDF.type, _D["ShiftSearchRegion"]))
    if search is None:
        return

    activity = names["activity"] if search.searched else None
    for axis, number, source in (("transmitted", search.shift_t, search.source_t),
                                 ("reflected", search.shift_r, search.source_r)):
        if axis not in axes:
            continue
        # A computed shift names the search that chose it; one re-applied
        # without a search (a legacy record's stored shift, no evidence
        # recorded) names the test, as the test's other computed values do.
        generated_by = (activity or test_node) if source == COMPUTED_SOURCE else None
        value(test_node, SHIFT_PROPERTIES[axis], number, uncertainty=search.uncertainty(axis), source=source,
              activity=generated_by)
    if search.front_index is not None:
        graph.add((test_node, _D["hasFrontIndex"], Literal(int(search.front_index), datatype=XSD.integer)))
    if activity is None:
        return

    method = URIRef(DYN_NS + str(search.method))
    graph.add((test_node, _D["hasShiftSearch"], activity))
    graph.add((activity, RDF.type, _D["ShiftSearchActivity"]))
    graph.add((activity, _D["hasShiftSearchMethod"], method))
    graph.add((method, RDF.type, _D["ShiftSearchMethod"]))
    graph.add((activity, _PROV_USED, align_node))
    graph.add((align_node, RDF.type, _D["AlignmentParams"]))
    for prop, number in (("hasPopulationSize", search.population_size),
                         ("hasAgreementTolerance", search.agreement_tolerance),
                         ("hasRunsPerPass", search.runs_per_pass)):
        if number is not None:
            graph.add((activity, _D[prop], Literal(int(number), datatype=XSD.integer)))
    graph.add((activity, _D["isBoxWidened"], Literal(bool(search.widened), datatype=XSD.boolean)))

    pass_nodes = []
    for number, record in enumerate(search.passes, start=1):
        node = URIRef(f"{names['pass']}_{number}")
        pass_nodes.append(node)
        graph.add((activity, _D["hasShiftSearchPass"], node))
        graph.add((node, RDF.type, _D["ShiftSearchPass"]))
        graph.add((node, _D["hasPassNumber"], Literal(number, datatype=XSD.integer)))
        graph.add((node, _D["hasFirstSeed"], Literal(int(record.first_seed), datatype=XSD.integer)))
        graph.add((node, _D["hasRunCount"], Literal(int(record.run_count), datatype=XSD.integer)))
        graph.add((node, _D["hasAgreeingRunCount"], Literal(int(record.agreeing), datatype=XSD.integer)))
        for k, (axis, box) in enumerate((("transmitted", record.bounds_t), ("reflected", record.bounds_r))):
            if axis not in axes or box is None:
                continue
            corridor(node, axis, box)
            median_prop = f"{DYN_NS}has{axis.capitalize()}ShiftMedian"
            value(node, median_prop, record.median[k], uncertainty=record.spread[k])

    run = names["run"]
    graph.add((activity, _D["hasChosenShiftRun"], run))
    graph.add((run, RDF.type, _D["ShiftSearchRun"]))
    graph.add((run, _D["inShiftSearchPass"], pass_nodes[-1]))
    graph.add((run, _D["hasSeed"], Literal(int(search.seed), datatype=XSD.integer)))
    if search.fitness is not None:
        graph.add((run, _D["hasFitnessValue"], Literal(float(search.fitness), datatype=XSD.double)))
    for axis, number in (("transmitted", search.shift_t), ("reflected", search.shift_r)):
        if axis in axes:
            value(run, SHIFT_PROPERTIES[axis], number)


# ============================================================================
# Reading
# ============================================================================

def _int(graph: Graph, node: Any, prop: URIRef) -> int | None:
    value = graph.value(node, prop)
    return None if value is None else int(round(float(value.toPython())))


def _qv(graph: Graph, node: Any, prop: URIRef) -> tuple[float | None, float | None, str | None]:
    """``(value, uncertainty, dc:source)`` of the QV behind *prop*, or ``(None, None, None)``."""
    bnode = graph.value(node, prop)
    if bnode is None:
        return None, None, None
    number = graph.value(bnode, URIRef("http://qudt.org/schema/qudt/numericValue"))
    unc = graph.value(bnode, URIRef("http://qudt.org/schema/qudt/standardUncertainty"))
    source = graph.value(bnode, _DC_SOURCE)
    return (None if number is None else float(number.toPython()),
            None if unc is None else float(unc.toPython()),
            None if source is None else str(source))


def _box(graph: Graph, node: Any, prop: URIRef) -> tuple[int, int] | None:
    from dynamat.ontology.query.quantity_helpers import extract_bounds_dict, is_bounds_bnode

    bnode = graph.value(node, prop)
    if bnode is None or not is_bounds_bnode(graph, bnode):
        return None
    bounds = extract_bounds_dict(graph, bnode)
    if "lower_bound" not in bounds or "upper_bound" not in bounds:
        return None
    return int(round(bounds["lower_bound"])), int(round(bounds["upper_bound"]))


def alignment_node(graph: Graph, test_node: URIRef) -> URIRef | None:
    """The test's ``dyn:AlignmentParams`` node (``dyn:hasAlignmentParams``, else the one typed so)."""
    node = graph.value(test_node, _D["hasAlignmentParams"])
    if node is None:
        node = next(iter(graph.subjects(RDF.type, _D["AlignmentParams"])), None)
    return node


def is_elastic_test(graph: Graph, test_node: URIRef) -> bool:
    """The record is an elastic bar-on-bar test (``dyn:hasTestType dyn:ElasticTest``): one shift."""
    return (test_node, URIRef(DYN_NS + "hasTestType"), URIRef(DYN_NS + "ElasticTest")) in graph


def is_legacy(graph: Graph, test_node: URIRef) -> bool:
    """The record keeps its alignment in the schema before 2026-10-16 (results on ``dyn:AlignmentParams``)."""
    node = alignment_node(graph, test_node)
    return node is not None and graph.value(node, _D["hasTransmittedShiftValue"]) is not None


def read_box(graph: Graph, test_node: URIRef, *, is_elastic: bool) -> dict[str, Any]:
    """
    The requested box and its region, as alignment form data.

    New schema: each corridor on ``dyn:AlignmentParams``; a shift with no
    corridor whose result is ``"User"`` gets a box pinned to its value
    (how the alignment form sets a shift by hand).  Legacy schema: the
    stored search bounds (pinned for shifts set by hand).

    Returns
    -------
    dict
        ``dyn:hasTransmittedShift`` (and ``dyn:hasReflectedShift`` on a
        specimen test) as bounds dicts (:func:`box_dict`), and
        ``dyn:hasShiftSearchRegion`` when stored; empty without an
        alignment.
    """
    from dynamat.ontology.types import USER_SOURCE

    node = alignment_node(graph, test_node)
    if node is None:
        return {}
    axes = ("transmitted",) if is_elastic else ("transmitted", "reflected")
    out: dict[str, Any] = {}
    if is_legacy(graph, test_node):
        for axis in axes:
            lo, hi = (_int(graph, node, URIRef(DYN_NS + p)) for p in LEGACY_BOX_PROPERTIES[axis])
            if lo is not None and hi is not None:
                out[SHIFT_PROPERTIES[axis]] = box_dict(lo, hi)
        return out
    for axis in axes:
        prop = URIRef(SHIFT_PROPERTIES[axis])
        box = _box(graph, node, prop)
        if box is None:
            number, _, source = _qv(graph, test_node, prop)
            if number is not None and source == USER_SOURCE:
                box = (int(round(number)),) * 2
        if box is not None:
            out[SHIFT_PROPERTIES[axis]] = box_dict(*box)
    region = graph.value(node, _D["hasShiftSearchRegion"])
    if region is not None:
        out[SHIFT_SEARCH_REGION] = str(region)
    return out


def read_shift_search(graph: Graph, test_node: URIRef, *, is_elastic: bool) -> ShiftSearch | None:
    """
    The record's alignment results and search, in either schema; ``None`` when it has no shifts.

    New schema: the result shifts and front index on the test, the
    activity, its passes (by number) and chosen run.  Legacy schema: the
    shifts, seed, one source and the front index on ``dyn:AlignmentParams``
    (:attr:`ShiftSearch.legacy`, no passes).
    """
    from dynamat.ontology.types import COMPUTED_SOURCE

    node = alignment_node(graph, test_node)
    if is_legacy(graph, test_node):
        shift_t = _int(graph, node, _D["hasTransmittedShiftValue"])
        shift_r = 0 if is_elastic else (_int(graph, node, _D["hasReflectedShiftValue"]) or 0)
        source = str(graph.value(node, _D["hasShiftSource"]) or COMPUTED_SOURCE)
        front = _int(graph, node, _D["hasFrontIndex"])
        return ShiftSearch(shift_t, shift_r, source, source, front_index=front,
                           seed=_int(graph, node, _D["hasAlignmentSeed"]), legacy=True)

    number_t, _, source_t = _qv(graph, test_node, _D["hasTransmittedShift"])
    if number_t is None:
        return None
    number_r, _, source_r = (0.0, None, source_t) if is_elastic else _qv(graph, test_node,
                                                                          _D["hasReflectedShift"])
    front = _int(graph, test_node, _D["hasFrontIndex"])
    base = dict(shift_t=int(round(number_t)), shift_r=int(round(number_r or 0.0)),
                source_t=source_t or COMPUTED_SOURCE, source_r=source_r or COMPUTED_SOURCE, front_index=front)
    activity = graph.value(test_node, _D["hasShiftSearch"])
    if activity is None:
        return ShiftSearch(**base)

    passes = []
    for p in graph.objects(activity, _D["hasShiftSearchPass"]):
        median_t, spread_t, _ = _qv(graph, p, _D["hasTransmittedShiftMedian"])
        median_r, spread_r, _ = _qv(graph, p, _D["hasReflectedShiftMedian"])
        passes.append((_int(graph, p, _D["hasPassNumber"]) or 0, SearchPassRecord(
            bounds_t=_box(graph, p, _D["hasTransmittedShift"]),
            bounds_r=None if is_elastic else _box(graph, p, _D["hasReflectedShift"]),
            first_seed=_int(graph, p, _D["hasFirstSeed"]) or 0,
            run_count=_int(graph, p, _D["hasRunCount"]) or 0,
            median=(median_t if median_t is not None else float(base["shift_t"]),
                    median_r if median_r is not None else float(base["shift_r"])),
            spread=(spread_t or 0.0, spread_r or 0.0),
            agreeing=_int(graph, p, _D["hasAgreeingRunCount"]) or 0,
        )))
    run = graph.value(activity, _D["hasChosenShiftRun"])
    fitness = graph.value(run, _D["hasFitnessValue"]) if run is not None else None
    widened = graph.value(activity, _D["isBoxWidened"])
    method = graph.value(activity, _D["hasShiftSearchMethod"])
    return ShiftSearch(
        **base,
        method=None if method is None else str(method).rsplit("#", 1)[-1],
        passes=tuple(record for _, record in sorted(passes, key=lambda item: item[0])),
        seed=_int(graph, run, _D["hasSeed"]) if run is not None else None,
        fitness=None if fitness is None else float(fitness.toPython()),
        widened=bool(widened.toPython()) if widened is not None else False,
        population_size=_int(graph, activity, _D["hasPopulationSize"]),
        agreement_tolerance=_int(graph, activity, _D["hasAgreementTolerance"]),
        runs_per_pass=_int(graph, activity, _D["hasRunsPerPass"]),
    )
