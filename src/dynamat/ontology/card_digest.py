"""Card value digests: one checksum for the values a parameter or bounds card holds.

Role
----
A simulation reads a parameter card, a calibration run reads a bounds card,
and a forked or continued run starts from its parent's card.  Each of them
records which card it read, and this checksum records what the card held
then, so a later change to the card can be told apart from the card the run
used.

The checksum is of the card's values, not of its file.  A card file is
rewritten without a change of value often: a migration renames a predicate,
an in-place re-save rewrites the quality scores, an export changes the
number formatting.  None of these changes what a run or a simulation took
from the card, so none of them changes this checksum.  What it covers:

- every number the card holds under a parameter property of a registered
  constitutive model (``param_map`` and ``bounds_props``): the value of a
  parameter card, the corridor of a bounds card;
- the reference strain rate (``dyn:hasReferenceStrainRate``), which the
  rate term of both is expressed against.

What it leaves out: labels, stamps, standard uncertainties, applicability
ranges, derivation ranges and quality scores.

The hashed text is specified on ``dyn:SHA256_ValueDigest`` in the ontology
(``class_individuals/information_object_individuals.ttl``), so anyone can
recompute it without this code: a header line, then one sorted line per
number, ``<property> <field> <%.17g of the number>``.  Qt-free.

Ontology Terms
--------------
- ``dyn:SHA256_ValueDigest`` -- the algorithm, and the specification of
  the text
- ``dyn:hasChecksum`` / ``dyn:hasChecksumAlgorithm`` -- on the card
- ``dyn:hasReferenceStrainRate`` -- the reference strain rate
- ``qudt:numericValue`` / ``qudt:lowerBound`` / ``qudt:upperBound`` -- the
  fields of a value node

Related Modules
---------------
- :mod:`dynamat.ontology.payload_checksum` -- records this checksum on a
  run's usage of the card, and on a card's derivation from its parent
- :mod:`dynamat.models.constitutive` -- the registry that names each
  model's parameter properties

Public API
----------
- :func:`card_values_text` / :func:`card_value_digest`
- :func:`stamp_card_digest`
"""

from __future__ import annotations

import hashlib
import logging
from functools import lru_cache

from rdflib import Graph, Literal, Namespace, URIRef

from .payload_checksum import DYN, VALUE_DIGEST, write_checksum

logger = logging.getLogger(__name__)

QUDT = Namespace("http://qudt.org/schema/qudt/")

# The first line of the hashed text; its number changes if the text does.
_HEADER = "dynamat card values 1"

# The fields of a value node, as the hashed text names them.
_FIELDS: dict[URIRef, str] = {
    QUDT.numericValue: "numericValue",
    QUDT.lowerBound: "lowerBound",
    QUDT.upperBound: "upperBound",
}

# The field name of a number stated directly, without a value node.
_PLAIN_FIELD = "value"

# Seventeen significant digits write every double exactly, in a format any
# language's printf reproduces.
_NUMBER_FORMAT = ".17g"

# Values a card holds besides its model's parameters.
_REFERENCE_PROPERTIES = ("hasReferenceStrainRate",)


@lru_cache(maxsize=1)
def _value_properties() -> frozenset[URIRef]:
    """Every property whose numbers the checksum covers, over all registered models."""
    from dynamat.models.constitutive import available_models, get_model

    names = set(_REFERENCE_PROPERTIES)
    for key in available_models():
        model = get_model(key)
        names.update(local for local, _kind, _unit in model.param_map.values())
        names.update(prefixed.removeprefix("dyn:") for prefixed in model.bounds_props.values())
    return frozenset(DYN[name] for name in names)


def card_values_text(graph: Graph, card: URIRef | str) -> str | None:
    """
    Write out the values of *card* as the text its checksum is taken from.

    Parameters
    ----------
    graph : rdflib.Graph
        A graph holding the card (its own file, or the ontology's graph for
        a card in the catalog).
    card : URIRef or str
        The card.

    Returns
    -------
    str or None
        The text; ``None`` when the graph holds no value of the card.
    """
    card = URIRef(card)
    lines: list[str] = []
    for prop in _value_properties():
        name = prop.removeprefix(str(DYN))
        for value in graph.objects(card, prop):
            if isinstance(value, Literal):
                lines.extend(_line(name, _PLAIN_FIELD, value))
                continue
            for field, field_name in _FIELDS.items():
                for number in graph.objects(value, field):
                    lines.extend(_line(name, field_name, number))
    if not lines:
        return None
    return "\n".join([_HEADER, *sorted(lines)]) + "\n"


def _line(name: str, field: str, number: object) -> list[str]:
    """One line of the text, or none for a value that is not a number."""
    try:
        written = format(float(number.toPython() if isinstance(number, Literal) else number),
                         _NUMBER_FORMAT)
    except (TypeError, ValueError):
        logger.warning("Card value %s %s is not a number (%r); left out of its checksum",
                       name, field, number)
        return []
    return [f"{name} {field} {written}"]


def card_value_digest(graph: Graph, card: URIRef | str) -> str | None:
    """
    Return the checksum of *card*'s values.

    Returns
    -------
    str or None
        SHA-256 of :func:`card_values_text`, as lowercase hexadecimal;
        ``None`` when the graph holds no value of the card.
    """
    text = card_values_text(graph, card)
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stamp_card_digest(graph: Graph, card: URIRef | str) -> str | None:
    """
    Set the checksum of *card*'s values on the card, replacing any other.

    Called by every writer of a card, after its values are in *graph*.

    Returns
    -------
    str or None
        The checksum written; ``None`` (and nothing written) when the
        card holds no value.
    """
    digest = card_value_digest(graph, card)
    if digest is not None:
        write_checksum(graph, URIRef(card), digest, VALUE_DIGEST)
    return digest
