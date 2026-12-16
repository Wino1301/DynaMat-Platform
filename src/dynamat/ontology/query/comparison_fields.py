"""
Values by which a set of loaded tests can be told apart.

Role
----
Plots that overlay several tests can color each curve by a value of its
test (``gui/widgets/plotting/color_by.py``).  This module says which values
there are: it reads one flat :data:`Record` per test, from the saved test
and specimen records and from the curve itself, and lists the values that
differ between the records as :class:`ComparisonField` objects.

Which properties are offered, what they are called and in which unit they
are shown comes from the ontology, not from a list here:

- a measurement, when its property has a form name or a unit;
- another number, when its property has a form name (a volume fraction);
- a link to a catalog entry (material, batch, pulse shaper), when its
  property has a form name; links to other records (a simulation, a
  geometry model) are not offered.

Only what is stated on the test and the specimen themselves is read.  The
settings of the analysis (window indices, shifts, thresholds) sit on nodes
of their own, and stamps and IDs are neither numbers nor entries.

Ontology Terms
--------------
- ``gui:hasDisplayName`` (else ``rdfs:label``) -- a value's name;
  ``gui:hasGroupOrder`` / ``gui:hasDisplayOrder`` -- its place in the list
- ``dyn:hasUnit`` -- the unit it is compared and shown in
- ``dyn:hasSpecimenBatchID`` -- followed for the values a specimen inherits
- ``dyn:Activity`` / ``dyn:Specimen`` / ``dyn:SpecimenModel`` -- the
  classes whose instances are records, not catalog entries

Related Modules
---------------
- :mod:`dynamat.ontology.query.quantity_helpers` -- decodes the measurements
- :mod:`dynamat.ontology.query.batch_inheritance` -- the inherited set
- :mod:`dynamat.gui.widgets.plotting.color_by` -- colors and the selector

Public API
----------
- :class:`ComparisonField`
- :func:`curve_values` / :func:`record_values` -- one test's values
- :func:`differing_fields` -- those that differ between tests
- :data:`MEAN_STRAIN_RATE` -- key of the calibration wizard's default
"""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from rdflib import Graph, Literal, Namespace, RDFS, URIRef
from rdflib.term import Node

from .batch_inheritance import BATCH_OWNED_PREDICATE_URIS
from .quantity_helpers import extract_measurement_dict, preferred_measurement

if TYPE_CHECKING:
    from ..manager import OntologyManager

logger = logging.getLogger(__name__)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")

# Where a value comes from, in the order the values are listed.
CURVE, TEST, SPECIMEN = "Curve", "Test", "Specimen"
_SECTIONS = (CURVE, TEST, SPECIMEN)

#: (section, property URI or curve value name)
FieldKey = tuple[str, str]
#: One test's values: a number in the property's unit, or a category's name.
Record = dict[FieldKey, float | str]

MEAN_STRAIN_RATE: FieldKey = (CURVE, "mean_strain_rate")
PEAK_STRESS: FieldKey = (CURVE, "peak_stress")
MAX_STRAIN: FieldKey = (CURVE, "max_strain")

# Name and unit of the values taken from the curve; the units are the
# processed file's.
_CURVE_FIELDS: dict[FieldKey, tuple[str, str]] = {
    MEAN_STRAIN_RATE: ("Mean Strain Rate", "/s"),
    PEAK_STRESS: ("Peak True Stress", "MPa"),
    MAX_STRAIN: ("Maximum True Strain", ""),
}

# Instances of these are records with a file of their own, not catalog entries.
_RECORD_CLASSES = frozenset({DYN.Activity, DYN.Specimen, DYN.SpecimenModel})


@dataclass(frozen=True)
class ComparisonField:
    """
    One value, for each of the compared tests.

    Attributes
    ----------
    key : tuple of (str, str)
        Section (``"Curve"``, ``"Test"``, ``"Specimen"``) and property URI
        or curve value name.
    name : str
        What the value is called, e.g. ``"Striker Velocity"``.
    unit : str
        Unit symbol; empty for a category or a pure number.
    values : tuple of (float, str or None)
        One per test, in the order the records were given; ``None`` where
        a test has none.
    names : tuple of str
        A category's names in alphabetical order; empty for a number.
    """

    key: FieldKey
    name: str
    unit: str
    values: tuple[float | str | None, ...]
    names: tuple[str, ...] = ()

    def among(self, tests: Sequence[int]) -> ComparisonField:
        """The same value for some of the tests only, given by index.

        :attr:`names` stays whole, so a category keeps its color when the
        tests of another one are left out.
        """
        return replace(self, values=tuple(self.values[i] for i in tests))

    @property
    def label(self) -> str:
        """Name and unit, e.g. ``"Striker Velocity (m/s)"``."""
        suffix = f" ({self.unit})"
        # Some form names carry their unit already ("Original Mass (g)").
        return self.name if not self.unit or self.name.endswith(suffix) else self.name + suffix

    def tag(self, name: str, index: int) -> str:
        """*name* followed by the value of test *index*, when it has one."""
        value = self.values[index]
        if value is None:
            return name
        if isinstance(value, str):
            return f"{name}, {value}"
        return f"{name}, {format_number(value)} {self.unit}".rstrip()


def format_number(value: float) -> str:
    """*value* to four significant digits, without an exponent above 1000."""
    return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def curve_values(
    stress: np.ndarray, strain: np.ndarray, strain_rate: np.ndarray, window: np.ndarray,
) -> Record:
    """
    The values of one test's curve.

    Parameters
    ----------
    stress, strain, strain_rate : numpy.ndarray
        True stress in MPa, true strain, and true strain rate in 1/s.
    window : numpy.ndarray of bool
        The points that describe the test: the loading window, without the
        unloading, whose falling rate would pull the mean down.

    Returns
    -------
    dict
        Mean strain rate, peak stress and maximum strain in the window;
        empty when the window is.
    """
    if not np.any(window):
        return {}
    values = {
        MEAN_STRAIN_RATE: float(np.mean(np.abs(strain_rate[window]))),
        PEAK_STRESS: float(np.max(stress[window])),
        MAX_STRAIN: float(np.max(strain[window])),
    }
    return {key: value for key, value in values.items() if math.isfinite(value)}


def record_values(
    ontology_manager: OntologyManager,
    graph: Graph,
    test: str | None,
    specimen: str | None,
) -> Record:
    """
    The values of one test's saved records.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Supplies the annotations, the catalog entries and the units.
    graph : rdflib.Graph
        Holds the records: the files of one test, or the shared graph once
        a loader has read them into it.
    test, specimen : str or None
        Full URIs; ``None`` skips that record.

    Returns
    -------
    dict
        Properties the module docstring's rules admit, with the specimen's
        inherited batch values filled in.
    """
    values: Record = {}
    for section, uri in ((TEST, test), (SPECIMEN, specimen)):
        if uri is None:
            continue
        node = URIRef(uri)
        for prop in set(graph.predicates(node)):
            value = _read(ontology_manager, graph, prop, list(graph.objects(node, prop)))
            if value is not None:
                values[(section, str(prop))] = value

    batch = graph.value(URIRef(specimen), DYN.hasSpecimenBatchID) if specimen else None
    if batch is not None:
        shared = ontology_manager.graph
        for prop in BATCH_OWNED_PREDICATE_URIS:
            objects = list(shared.objects(batch, URIRef(prop)))
            value = _read(ontology_manager, shared, URIRef(prop), objects)
            if value is not None:
                values.setdefault((SPECIMEN, prop), value)
    return values


def differing_fields(
    ontology_manager: OntologyManager,
    records: Sequence[Mapping[FieldKey, float | str]],
    *,
    max_categories: int,
    always: Collection[FieldKey] = (),
) -> list[ComparisonField]:
    """
    The values that differ between *records*.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Supplies names, units and the order.
    records : sequence of mapping
        One per test; see :func:`curve_values` and :func:`record_values`.
    max_categories : int
        A category with more different names than this is left out: the
        caller cannot show them apart.
    always : collection of key, optional
        Values to list even when they are the same for every test.

    Returns
    -------
    list of ComparisonField
        Curve, test, then specimen values, each in form order.
    """
    fields = []
    for key in dict.fromkeys(k for record in records for k in record):
        values = tuple(record.get(key) for record in records)
        if key in always or _differ(values, max_categories):
            name, unit, order = _describe(ontology_manager, key)
            names = tuple(sorted({v for v in values if isinstance(v, str)}))
            fields.append((order, ComparisonField(key, name, unit, values, names)))
    return [field for _, field in sorted(fields, key=lambda item: item[0])]


def _differ(values: Sequence[float | str | None], max_categories: int) -> bool:
    """Whether *values* tell at least two tests apart, and legibly."""
    distinct = {v for v in values if v is not None}
    if len(distinct) < 2:
        return False
    if any(isinstance(v, str) for v in distinct):
        return len(distinct) <= max_categories
    # As shown: a difference in later digits could not be read off the key.
    return format_number(min(distinct)) != format_number(max(distinct))


def _describe(
    ontology_manager: OntologyManager, key: FieldKey,
) -> tuple[str, str, tuple[int, float, float, str]]:
    """Name, unit symbol and sort order of the value at *key*."""
    section, local = key
    place = _SECTIONS.index(section)
    if section == CURVE:
        name, unit = _CURVE_FIELDS[key]
        return name, unit, (place, 0.0, list(_CURVE_FIELDS).index(key), name)

    graph, prop = ontology_manager.graph, URIRef(local)
    name = str(
        graph.value(prop, GUI.hasDisplayName)
        or graph.value(prop, RDFS.label)
        or ontology_manager.namespace_manager.extract_local_name(local)
    ).strip()
    unit = ontology_manager.qudt_manager.get_unit_by_uri(str(graph.value(prop, DYN.hasUnit) or ""))
    group, position = (
        float(order) if (order := graph.value(prop, annotation)) is not None else math.inf
        for annotation in (GUI.hasGroupOrder, GUI.hasDisplayOrder)
    )
    symbol = unit.symbol if unit is not None and not _is_unitless(unit.uri) else ""
    return name, symbol, (place, group, position, name)


def _is_unitless(unit_uri: str) -> bool:
    return unit_uri.endswith("UNITLESS")


def _read(
    ontology_manager: OntologyManager, graph: Graph, prop: Node, objects: list[Node],
) -> float | str | None:
    """The value *objects* hold for *prop*; ``None`` when it is not offered."""
    shared = ontology_manager.graph
    named = shared.value(prop, GUI.hasDisplayName) is not None
    unit = str(shared.value(prop, DYN.hasUnit) or "")

    if (node := preferred_measurement(graph, objects, prop, shared)) is not None:
        if not named and (not unit or _is_unitless(unit)):
            return None
        return _in_unit(ontology_manager, extract_measurement_dict(graph, node), unit)
    if not named:
        return None
    if len(objects) == 1 and isinstance(objects[0], Literal):
        number = objects[0].toPython()
        is_number = isinstance(number, (int, float)) and not isinstance(number, bool)
        return float(number) if is_number and math.isfinite(number) else None
    if objects and all(isinstance(o, URIRef) for o in objects) and not _is_record(shared, prop):
        names = (
            shared.value(o, RDFS.label)
            or ontology_manager.namespace_manager.extract_local_name(str(o))
            for o in objects
        )
        return " + ".join(sorted(map(str, names)))
    return None


def _is_record(graph: Graph, prop: Node) -> bool:
    """Whether *prop* links to a record rather than to a catalog entry."""
    return any(
        parent in _RECORD_CLASSES
        for range_class in graph.objects(prop, RDFS.range)
        for parent in graph.transitive_objects(range_class, RDFS.subClassOf)
    )


def _in_unit(
    ontology_manager: OntologyManager, measurement: Mapping | None, unit: str,
) -> float | None:
    """*measurement* as a number in *unit*; ``None`` when it has no such number."""
    value = None if measurement is None else measurement.get("value")
    if value is None:
        return None
    stored = measurement.get("unit")
    qudt = ontology_manager.qudt_manager
    if unit and stored and qudt.normalize_unit_uri(stored) != qudt.normalize_unit_uri(unit):
        try:
            value = qudt.convert_value(float(value), stored, unit)
        except ValueError as exc:
            logger.warning("A stored value cannot be compared in %s: %s", unit, exc)
            return None
    return float(value) if math.isfinite(float(value)) else None
