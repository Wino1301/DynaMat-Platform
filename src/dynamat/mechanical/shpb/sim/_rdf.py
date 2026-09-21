"""
Shared RDF read helpers for the SHPB-sim resolver + runner.

Role
----
Both the resolver (input resolution) and the runner (orchestration) read
scalars out of *user-data* TTL files parsed into a private ``rdflib``
graph — specimen / card / bundle files are user data, not loaded into the
central :class:`~dynamat.ontology.manager.OntologyManager` index. This
module holds the two idioms they share so they stay a single source of
truth: a logging-safe turtle parse and a QuantityValue-BNode numeric read.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — the measurement BNode pattern :func:`qv_numeric`
  reads; see the measurement pattern in ``src/dynamat/ontology/README.md``
- ``qudt:numericValue`` — the scalar pulled off that BNode

Note
----
A graph-level ``qudt:numericValue`` reader of this exact shape recurs in
~12 modules across the platform (``reprocess``, ``calibration_browse_queries``,
``instance_query_builder``, ``specimen_loader``, ``consensus_runner``, ...).
Converging all of them onto one canonical helper is a separate, deferred
cross-module pass; this helper is intentionally scoped to the ``sim``
subpackage until that session lands.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.resolver` — input resolution
- :mod:`dynamat.mechanical.shpb.sim.runner` — orchestration + geometry read
"""
from __future__ import annotations

import logging
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef

logger = logging.getLogger(__name__)

# Shared namespaces for the sim subpackage's private-graph reads. Centralised
# here so the resolver and runner bind the same URIs (single source of truth).
DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")


def parse_ttl(path: str | Path) -> Graph | None:
    """
    Parse a turtle file into a graph, degrading to ``None`` on failure.

    Parameters
    ----------
    path : str or pathlib.Path
        The TTL file to parse. Callers glob for the file first, so a parse
        error here means malformed turtle, not a missing path.

    Returns
    -------
    rdflib.Graph or None
        The parsed graph, or ``None`` (logged at WARNING) when the file
        cannot be parsed.
    """
    try:
        return Graph().parse(path, format="turtle")
    except Exception as exc:  # noqa: BLE001 - degrade to None on bad TTL
        logger.warning("Could not parse TTL %s: %s", path, exc)
        return None


def qv_numeric(graph: Graph, subject: URIRef, predicate: URIRef) -> float | None:
    """
    First ``qudt:numericValue`` reachable through *predicate*'s QV BNode.

    Walks ``subject -predicate-> QV BNode -qudt:numericValue-> Literal`` and
    returns the literal as a float. Returns ``None`` when the predicate is
    absent, the BNode carries no numeric value, or the value is non-numeric.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph to read from.
    subject : rdflib.URIRef
        Subject the QuantityValue hangs off.
    predicate : rdflib.URIRef
        Predicate linking *subject* to its QuantityValue BNode.

    Returns
    -------
    float or None
    """
    for qv in graph.objects(subject, predicate):
        for val in graph.objects(qv, QUDT.numericValue):
            if isinstance(val, Literal):
                try:
                    return float(val.toPython())
                except (TypeError, ValueError):
                    return None
    return None
