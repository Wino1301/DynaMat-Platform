"""
Operator value pairs on an SHPB test record: the computed value always, the operator's beside it.

Role
----
An operator-set value carries more weight than a computed one (user
decision, 2026-10-19).  For the analysis choices an operator may set over
the method's value, a record keeps both, as two values of the SAME
property told apart by ``dc:source``:

- the **computed** value (``dc:source "Computed"``, ``prov:wasGeneratedBy``
  the activity that produced it), always;
- the **operator's** value (``dc:source "User"``, ``prov:wasDerivedFrom``
  the computed value it overrides), only when it differs.  It is the value
  the analysis used: the **effective** value is the operator's, else the
  computed one.

The choices kept this way, per record:

- each pulse's window: a ``dyn:PulseWindow`` per source under
  ``dyn:hasPulseWindow`` on the pulse's ``dyn:PulseDetectionParams``
  (:func:`add_window`, :func:`read_window`);
- each pulse's ``dyn:hasPulsePoints``, the alignment's
  ``dyn:hasFrontThreshold`` and the segmentation's ``dyn:hasSegmentPoints``:
  unitless ``qudt:QuantityValue`` per source; each pulse's
  ``dyn:hasKTrials``: a ``dyn:KTrialsValue`` per source (``rdf:value``,
  the list; :func:`add_setting`, :func:`read_setting`);
- since 2026-12-22 the other numeric detection and segmentation settings:
  each pulse's ``dyn:hasMinSeparation`` / ``dyn:hasDetectionLowerBound`` /
  ``dyn:hasDetectionUpperBound`` and the segmentation's
  ``dyn:hasSegmentThreshold`` / ``dyn:hasSegmentSignTolerance`` (unitless
  QVs);
- the shifts on the test: written and read by
  :mod:`~dynamat.mechanical.shpb.io.shift_search` (the computed shift is
  the search's, ``prov:wasGeneratedBy`` the ``dyn:ShiftSearchActivity``),
  with :func:`operator_value` deciding whether the operator's is stored.

Each pulse's ``dyn:hasDetectionPolarity`` and ``dyn:hasSelectionMetric``
are not pairs: the record links the individual itself, which cannot carry
a source, so one that differs from the ontology default is the operator's
(user decision, 2026-12-22).

"Computed" is what the method decides today: the striker's 2L/C for the
pulse points, the ontology default for every other setting
(:func:`~dynamat.mechanical.shpb.pipeline.computed_settings`), the
detector's window from the effective detection parameters, the shift
search's choice.  A re-analysis recomputes the computed values and keeps
a stored operator value in effect (the readers hand back only the
operator's values as choices: :attr:`StoredPair.user`); a value equal to
the computed one is stored once, as computed (:func:`operator_value`), so
accepting the method's value drops the operator's.

Records written before 2026-10-19 (2026-12-22 for the settings added then)
keep one value: a plain literal (the settings), the flat
``dyn:hasStartIndex`` / ``dyn:hasEndIndex`` with the deprecated ``dyn:hasWindowSource`` on the detection node, a shift with
the deprecated ``dyn:hasShiftSource``.  A legacy value with no source, or
with source ``"User"``, reads as the operator's (no computed sibling until
the next re-analysis computes one); one marked ``"Computed"`` reads as the
computed value.  A re-analysis then stores it as computed when it equals
the recomputed value.

Ontology Terms
--------------
- ``dyn:PulseWindow`` / ``dyn:hasPulseWindow`` -- a pulse's window, per source
- ``dyn:hasStartIndex`` / ``dyn:hasEndIndex`` / ``dyn:hasWindowLength``
  -- the window's range (on the window; on the detection node, legacy)
- ``dyn:hasWindowSource`` -- deprecated, read only
- ``dyn:hasPulsePoints`` / ``dyn:hasFrontThreshold`` /
  ``dyn:hasSegmentPoints`` -- unitless QV pairs (plain literals, legacy)
- ``dyn:hasKTrials`` / ``dyn:KTrialsValue`` / ``rdf:value`` -- the
  k-trials pair (a plain string, legacy)
- ``dyn:hasMinSeparation`` / ``dyn:hasDetectionLowerBound`` /
  ``dyn:hasDetectionUpperBound`` / ``dyn:hasSegmentThreshold`` /
  ``dyn:hasSegmentSignTolerance`` -- unitless QV pairs (plain literals, legacy)
- ``dc:source`` -- ``"Computed"`` / ``"User"``
- ``prov:wasGeneratedBy`` -- a computed value's activity (the test)
- ``prov:wasDerivedFrom`` -- an operator value's computed value

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- writes the pairs
- :mod:`dynamat.mechanical.shpb.io.ttl_loader` -- the wizard's reader
- :mod:`dynamat.services.shpb_tests` -- the headless service's reader
- :mod:`dynamat.mechanical.shpb.io.shift_search` -- the shifts' pair
- :mod:`dynamat.mechanical.shpb.pipeline` -- the computed settings
  (:func:`~dynamat.mechanical.shpb.pipeline.computed_settings`) and the
  effective windows (:func:`~dynamat.mechanical.shpb.pipeline.settle_windows`)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD

logger = logging.getLogger(__name__)

DYN_NS = "https://dynamat.utep.edu/ontology#"
_DC_SOURCE = URIRef("http://purl.org/dc/terms/source")
_PROV_DERIVED = URIRef("http://www.w3.org/ns/prov#wasDerivedFrom")
_PROV_GENERATED = URIRef("http://www.w3.org/ns/prov#wasGeneratedBy")
_QUDT_VALUE = URIRef("http://qudt.org/schema/qudt/numericValue")

COMPUTED = "Computed"
USER = "User"

#: The settings kept as operator value pairs (property URIs).
PULSE_POINTS = f"{DYN_NS}hasPulsePoints"
K_TRIALS = f"{DYN_NS}hasKTrials"
FRONT_THRESHOLD = f"{DYN_NS}hasFrontThreshold"
SEGMENT_POINTS = f"{DYN_NS}hasSegmentPoints"
MIN_SEPARATION = f"{DYN_NS}hasMinSeparation"
LOWER_BOUND = f"{DYN_NS}hasDetectionLowerBound"
UPPER_BOUND = f"{DYN_NS}hasDetectionUpperBound"
SEGMENT_THRESHOLD = f"{DYN_NS}hasSegmentThreshold"
SIGN_TOLERANCE = f"{DYN_NS}hasSegmentSignTolerance"
#: Setting -> the kind of its values: ``"count"`` (an integer sample count in a
#: unitless QV), ``"real"`` (a unitless QV), ``"list"`` (a comma-separated list of
#: numbers in a ``dyn:KTrialsValue``, ``rdf:value``).
SETTINGS: dict[str, str] = {
    PULSE_POINTS: "count", K_TRIALS: "list", MIN_SEPARATION: "count",
    LOWER_BOUND: "count", UPPER_BOUND: "count",
    FRONT_THRESHOLD: "real", SEGMENT_POINTS: "count", SEGMENT_THRESHOLD: "real", SIGN_TOLERANCE: "real",
}
#: The per-pulse settings (on each dyn:PulseDetectionParams).
PULSE_SETTINGS = (PULSE_POINTS, K_TRIALS, MIN_SEPARATION, LOWER_BOUND, UPPER_BOUND)
#: The settings on the dyn:SegmentationParams.
SEGMENTATION_SETTINGS = (SEGMENT_POINTS, SEGMENT_THRESHOLD, SIGN_TOLERANCE)
#: Settings whose 0 is a value (a search from the first sample, a strict sign
#: floor), although a measurement field reads a 0 as "not filled".
ZERO_SETTINGS = frozenset({MIN_SEPARATION, LOWER_BOUND, UPPER_BOUND, SEGMENT_THRESHOLD, SIGN_TOLERANCE})

#: A pulse's window: the link and the window node's fields.
PULSE_WINDOW = f"{DYN_NS}hasPulseWindow"
START_INDEX = f"{DYN_NS}hasStartIndex"
END_INDEX = f"{DYN_NS}hasEndIndex"
WINDOW_LENGTH = f"{DYN_NS}hasWindowLength"
WINDOW_SOURCE = f"{DYN_NS}hasWindowSource"   # deprecated 2026-10-19
#: Window outputs on a detection node (the link, and the legacy flat fields):
#: never detection inputs, never carried in form data to a writer.
WINDOW_PROPERTIES = frozenset({PULSE_WINDOW, START_INDEX, END_INDEX, WINDOW_LENGTH, WINDOW_SOURCE})

UNITLESS = "unit:UNITLESS"
DIMENSIONLESS = "qkdv:Dimensionless"

def slot(prop: str, pulse: str | None = None) -> str:
    """Key of one setting in ``state.operator_settings`` / :func:`~dynamat.mechanical.shpb.pipeline.computed_settings`.

    The property URI; a per-pulse setting (:data:`PULSE_SETTINGS`) is
    ``"<pulse>|<property URI>"``.
    """
    return prop if pulse is None else f"{pulse}|{prop}"


#: Relative tolerance under which a typed real setting equals the computed
#: one (the form holds 6 decimals; the threshold's default is 0.08).
_REL_TOL = 1e-9


@dataclass(frozen=True)
class StoredPair:
    """
    One stored analysis choice: its computed value and the operator's.

    Attributes
    ----------
    computed : Any or None
        The method's value (a number, or ``(start, end)`` for a window);
        ``None`` when the record keeps none (a legacy record, or the
        method found nothing).
    user : Any or None
        The operator's value; ``None`` when the record keeps none.
    legacy : bool
        Read from the single-value schema of a record written before
        2026-10-19.
    """

    computed: Any | None = None
    user: Any | None = None
    legacy: bool = False

    @property
    def effective(self) -> Any | None:
        """The value the analysis used: the operator's, else the computed one."""
        return self.user if self.user is not None else self.computed

    @property
    def source(self) -> str | None:
        """``"User"`` when the operator's value is in effect, ``"Computed"`` for the method's, ``None`` for none."""
        if self.user is not None:
            return USER
        return COMPUTED if self.computed is not None else None


def k_list(value: Any) -> tuple[float, ...]:
    """The numbers of a k-trials list (``"6000,4000,2000"``; ``;`` also separates)."""
    if isinstance(value, (list, tuple)):
        return tuple(float(v) for v in value)
    return tuple(float(part) for part in str(value).replace(";", ",").split(",") if part.strip())


def normalise(prop: str, value: Any) -> Any:
    """*value* as its setting's kind stores it: an ``int`` count, a ``float`` or a list string."""
    if value is None:
        return None
    kind = SETTINGS[prop]
    if kind == "list":
        return value.strip() if isinstance(value, str) else ",".join(f"{v:g}" for v in k_list(value))
    if kind == "count":
        return int(round(float(value)))
    return float(value)


def zeros_kept(form: dict[str, Any], props: tuple[str, ...]) -> dict[str, Any]:
    """*form* with a 0 for each :data:`ZERO_SETTINGS` of *props* it lacks.

    The form reads a measurement field at 0 as "not filled" and leaves it
    out (``data_handler``); on these settings the 0 is the operator's
    value, and dropping it would store the default as the value used.
    """
    return {**{prop: 0.0 for prop in props if prop in ZERO_SETTINGS}, **form}


def same(a: Any, b: Any) -> bool:
    """Whether two values of one choice are equal.

    Windows and counts exactly, reals to :data:`_REL_TOL`, k-trials lists
    by their numbers (``"6000,4000,2000"`` equals ``"6000.0,4000.0,2000.0"``).
    """
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        try:
            return k_list(a) == k_list(b)
        except ValueError:
            return str(a).strip() == str(b).strip()
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        return tuple(int(v) for v in a) == tuple(int(v) for v in b)
    return math.isclose(float(a), float(b), rel_tol=_REL_TOL, abs_tol=0.0)


def operator_value(effective: Any | None, computed: Any | None) -> Any | None:
    """
    The operator's value to store beside *computed*, or ``None``.

    *effective* when it differs from *computed* (or when nothing was
    computed), else ``None``: a value equal to the method's is stored
    once, as computed, so an operator who accepts the method's value (or
    types it back) ends with the computed value only.

    Parameters
    ----------
    effective : Any or None
        The value the analysis used.
    computed : Any or None
        The method's value.

    Returns
    -------
    Any or None
    """
    if effective is None or same(effective, computed):
        return None
    return effective


# ============================================================================
# Writing
# ============================================================================

def _qv(
    graph: Graph, prop: str, number: float, *, source: str, activity: URIRef | None,
    ontology_graph: Graph | None, ns_manager: Any,
) -> BNode:
    from dynamat.gui.parsers import rdf_core

    qv: dict[str, Any] = {"value": float(number), "unit": UNITLESS, "quantity_kind": DIMENSIONLESS,
                          "source": source}
    if activity is not None:
        qv["activity"] = str(activity)
    return rdf_core.create_quantity_value(graph, qv, property_uri=prop, ontology_graph=ontology_graph,
                                          ns_manager=ns_manager)


def _list_node(graph: Graph, value: str, source: str) -> BNode:
    bnode = BNode()
    graph.add((bnode, RDF.type, URIRef(f"{DYN_NS}KTrialsValue")))
    graph.add((bnode, RDF.value, Literal(str(value), datatype=XSD.string)))
    graph.add((bnode, _DC_SOURCE, Literal(source, datatype=XSD.string)))
    return bnode


def add_setting(
    graph: Graph, node: URIRef, prop: str, *, computed: Any | None, effective: Any | None,
    generated_by: URIRef, ontology_graph: Graph | None = None, ns_manager: Any = None,
) -> None:
    """
    Write one setting's pair on *node*: the computed value, and the operator's when it differs.

    A unitless QV per value; a ``dyn:KTrialsValue`` (``rdf:value``) for
    ``dyn:hasKTrials``.

    Parameters
    ----------
    graph : rdflib.Graph
        Receives the triples.
    node : rdflib.URIRef
        The detection / alignment / segmentation node.
    prop : str
        One of :data:`SETTINGS`.
    computed : float or str or None
        The method's value (``None``: none known; the effective value is
        then written alone, as the operator's).
    effective : float or str or None
        The value the analysis used (``None``: nothing to write).
    generated_by : rdflib.URIRef
        The computed value's activity (the test).
    ontology_graph, ns_manager : optional
        Passed to :func:`~dynamat.gui.parsers.rdf_core.create_quantity_value`.
    """
    def value_node(value: Any, source: str, activity: URIRef | None) -> BNode:
        if SETTINGS[prop] == "list":
            bnode = _list_node(graph, normalise(prop, value), source)
            if activity is not None:
                graph.add((bnode, _PROV_GENERATED, activity))
            return bnode
        return _qv(graph, prop, float(normalise(prop, value)), source=source, activity=activity,
                   ontology_graph=ontology_graph, ns_manager=ns_manager)

    computed_node = None
    if computed is not None:
        computed_node = value_node(computed, COMPUTED, generated_by)
        graph.add((node, URIRef(prop), computed_node))
    user = operator_value(effective, computed)
    if user is not None:
        user_node = value_node(user, USER, None)
        graph.add((node, URIRef(prop), user_node))
        if computed_node is not None:
            graph.add((user_node, _PROV_DERIVED, computed_node))


def _window_node(graph: Graph, window: tuple[int, int], source: str) -> BNode:
    start, end = (int(v) for v in window)
    bnode = BNode()
    graph.add((bnode, RDF.type, URIRef(f"{DYN_NS}PulseWindow")))
    graph.add((bnode, URIRef(START_INDEX), Literal(start, datatype=XSD.integer)))
    graph.add((bnode, URIRef(END_INDEX), Literal(end, datatype=XSD.integer)))
    graph.add((bnode, URIRef(WINDOW_LENGTH), Literal(end - start, datatype=XSD.integer)))
    graph.add((bnode, _DC_SOURCE, Literal(source, datatype=XSD.string)))
    return bnode


def add_window(
    graph: Graph, node: URIRef, *, computed: tuple[int, int] | None, effective: tuple[int, int] | None,
    generated_by: URIRef,
) -> None:
    """
    Write one pulse's windows on its detection *node*: the computed ``dyn:PulseWindow``, and the operator's when it differs.

    Parameters
    ----------
    graph : rdflib.Graph
        Receives the triples.
    node : rdflib.URIRef
        The pulse's ``dyn:PulseDetectionParams``.
    computed : (int, int) or None
        The detector's window (``None``: the detector found none; the
        effective window is then written alone, as the operator's).
    effective : (int, int) or None
        The window the analysis used.
    generated_by : rdflib.URIRef
        The computed window's activity (the test).
    """
    link = URIRef(PULSE_WINDOW)
    computed_node = None
    if computed is not None:
        computed_node = _window_node(graph, computed, COMPUTED)
        graph.add((computed_node, _PROV_GENERATED, generated_by))
        graph.add((node, link, computed_node))
    user = operator_value(effective, computed)
    if user is not None:
        user_node = _window_node(graph, user, USER)
        graph.add((node, link, user_node))
        if computed_node is not None:
            graph.add((user_node, _PROV_DERIVED, computed_node))


# ============================================================================
# Reading
# ============================================================================

def _source(graph: Graph, node: Any) -> str | None:
    value = graph.value(node, _DC_SOURCE)
    return None if value is None else str(value)


def read_setting(graph: Graph, node: Any, prop: str) -> StoredPair:
    """
    The stored pair of one setting on *node*, in either schema.

    Unitless QVs (``rdf:value`` nodes for the k-trials) by ``dc:source``
    (one without, legacy: the operator's); a plain literal (legacy): the
    operator's.

    Parameters
    ----------
    graph : rdflib.Graph
        The record.
    node : rdflib term
        The detection / alignment / segmentation node.
    prop : str
        One of :data:`SETTINGS`.

    Returns
    -------
    StoredPair
        Integer counts as ``int``, the thresholds as ``float``, k-trials
        as the stored string.
    """
    def number(value: Any) -> Any:
        return normalise(prop, value)

    computed = user = None
    legacy = False
    for value in graph.objects(node, URIRef(prop)):
        if isinstance(value, Literal):
            user, legacy = number(value.toPython()), True
            continue
        raw = graph.value(value, RDF.value if SETTINGS[prop] == "list" else _QUDT_VALUE)
        if raw is None:
            continue
        source = _source(graph, value)
        if source == COMPUTED:
            computed = number(raw.toPython())
        else:
            user = number(raw.toPython())
            legacy = legacy or source is None
    return StoredPair(computed=computed, user=user, legacy=legacy)


def read_window(graph: Graph, node: Any) -> StoredPair:
    """
    The stored windows of one pulse's detection *node*, in either schema.

    ``dyn:PulseWindow`` nodes by ``dc:source``; the legacy flat
    ``dyn:hasStartIndex`` / ``dyn:hasEndIndex`` on the node with the
    deprecated ``dyn:hasWindowSource`` (``"Computed"``: the computed
    window; ``"User"`` or absent: the operator's).

    Returns
    -------
    StoredPair
        Windows as ``(start, end)`` integer pairs.
    """
    def window_of(subject: Any) -> tuple[int, int] | None:
        start, end = graph.value(subject, URIRef(START_INDEX)), graph.value(subject, URIRef(END_INDEX))
        if start is None or end is None:
            return None
        return int(start.toPython()), int(end.toPython())

    computed = user = None
    for window in graph.objects(node, URIRef(PULSE_WINDOW)):
        found = window_of(window)
        if found is None:
            continue
        if _source(graph, window) == COMPUTED:
            computed = found
        else:
            user = found
    if computed is not None or user is not None:
        return StoredPair(computed=computed, user=user)
    flat = window_of(node)
    if flat is None:
        return StoredPair()
    legacy_source = graph.value(node, URIRef(WINDOW_SOURCE))
    if legacy_source is not None and str(legacy_source) == COMPUTED:
        return StoredPair(computed=flat, legacy=True)
    return StoredPair(user=flat, legacy=True)


def setting_from_form(value: Any) -> Any | None:
    """A setting's value from a form-data value: a number (a plain number or a QV dict) or a k-trials string."""
    if isinstance(value, dict):
        value = value.get("value")
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value.strip()          # a k-trials list
    return float(value)
