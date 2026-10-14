"""
Provenance stamps on a saved record: who created it, when, with which build.

Role
----
The one implementation of the creation / modification stamps every
saved record carries (review finding H8, 2026-09-30):

- ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` / ``dyn:hasAppVersion``
  on a new record;
- on an edit, the stored ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate``
  kept, ``dyn:hasModifiedBy`` / ``dyn:hasModifiedDate`` added, and
  ``dyn:hasAppVersion`` refreshed to the build that made the edit.

:func:`apply_provenance_stamps` writes them into a form-data dict (the
property-URI -> value shape :class:`~dynamat.gui.parsers.InstanceWriter`
and :class:`~dynamat.gui.parsers.IndividualWriter` consume);
:func:`read_creation_stamps` reads a stored record's creation stamps
back so an edit can keep them.  Qt-free: the specimen form, the catalog
editor (``IndividualManagerWidget``) and non-GUI writers call the same
code, so a record written without the GUI carries the same provenance
chain.

Ontology Terms
--------------
- ``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy`` -- the ``dyn:User`` URI
- ``dyn:hasCreatedDate`` / ``dyn:hasModifiedDate`` -- ISO 8601 timestamp
  (the writer types it per the property's range)
- ``dyn:hasAppVersion`` -- ``dynamat.config.Config.VERSION``
- ``dyn:ProvenanceStampShape`` / ``dyn:ProvenanceStampRequiredShape`` --
  the shapes (``shapes/core_shapes.ttl``) the save gate checks them with

Related Modules
---------------
- :mod:`dynamat.gui.widgets.forms.specimen_form` -- specimen form save
- :mod:`dynamat.ontology.catalog` -- the catalog save's
  ``stamp_entity_metadata`` (the ``dyn:User`` / ``dyn:Laboratory``
  bootstrap exception, then this)
- :mod:`dynamat.services.specimens` -- the headless specimen save
- :mod:`dynamat.services.catalog` -- the headless catalog save (the
  catalog editor saves through it)
- :mod:`dynamat.config` -- ``config.VERSION``

Notes
-----
**New vs edit is the caller's decision**, made from the form mode, not
from the file on disk: a new record saved over an existing ID gets fresh
creation stamps (commit 9468e3b3).  The caller passes ``existing=None``
for a new record and the stored creation stamps (possibly empty) for an
edit.

**No user, no stamp.**  ``user`` empty raises :class:`MissingUserError`
before anything is written (commit b6b2b5cf); a record without
``dyn:hasCreatedBy`` would only be refused later by the save gate, with
a message pointing at the writer instead of the user selector.

**An edit of a record with no stored creation stamps** (authored before
H8 required them) credits the edit as its creation: ``dyn:hasCreatedBy``
/ ``dyn:hasCreatedDate`` are filled from this save, as the catalog editor
always did.  ``dyn:ProvenanceStampRequiredShape`` requires them, so the
alternative is a refused save.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from rdflib import Graph, URIRef
from rdflib.term import Node

from dynamat.config import config

logger = logging.getLogger(__name__)

_DYN = "https://dynamat.utep.edu/ontology#"

HAS_CREATED_BY = _DYN + "hasCreatedBy"
HAS_CREATED_DATE = _DYN + "hasCreatedDate"
HAS_MODIFIED_BY = _DYN + "hasModifiedBy"
HAS_MODIFIED_DATE = _DYN + "hasModifiedDate"
HAS_APP_VERSION = _DYN + "hasAppVersion"

#: The stamps an edit keeps from the stored record.
CREATION_STAMPS = (HAS_CREATED_BY, HAS_CREATED_DATE)

#: Every predicate :func:`apply_provenance_stamps` may write.
STAMP_PREDICATES = (
    HAS_CREATED_BY, HAS_CREATED_DATE, HAS_MODIFIED_BY, HAS_MODIFIED_DATE, HAS_APP_VERSION,
)


class MissingUserError(ValueError):
    """No active user: a record cannot be stamped, so it is not saved."""


def read_creation_stamps(graph: Graph, subject: Node) -> dict[str, str]:
    """
    Read a stored record's creation stamps.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the record (its TTL file, parsed).
    subject : rdflib.term.Node
        The record node.

    Returns
    -------
    dict of str to str
        Full predicate URI -> lexical value, for each of
        ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` the record has
        (first value if several).  Empty when it has none.
    """
    stamps: dict[str, str] = {}
    for predicate in CREATION_STAMPS:
        value = graph.value(subject, URIRef(predicate))
        if value is not None:
            stamps[predicate] = str(value)
    return stamps


def apply_provenance_stamps(
    data: dict[str, Any],
    user: str | None,
    *,
    existing: Mapping[str, Any] | None = None,
    now: datetime | None = None,
    app_version: str | None = None,
) -> dict[str, Any]:
    """
    Write the creation or modification stamps into a record's form data.

    Parameters
    ----------
    data : dict of str to Any
        Property-URI -> value form data; mutated in place.  Any stamp
        already in it, under its full or ``dyn:`` prefixed key, is
        replaced.
    user : str or None
        Full ``dyn:User`` URI of the person saving.
    existing : mapping or None, optional
        ``None`` for a new record.  For an edit, the stored record's
        creation stamps (:func:`read_creation_stamps`, or any mapping
        keyed by the full predicate URIs); may be empty.
    now : datetime or None, optional
        Timestamp to stamp; defaults to :func:`datetime.now`.
    app_version : str or None, optional
        Build to stamp; defaults to ``config.VERSION``.

    Returns
    -------
    dict of str to Any
        *data*, for chaining.

    Raises
    ------
    MissingUserError
        *user* is empty; *data* is left unchanged.
    """
    if not user:
        raise MissingUserError(
            "No active user: every saved record names who created it "
            "(dyn:hasCreatedBy) and who last modified it (dyn:hasModifiedBy)."
        )
    stamp_time = (now or datetime.now()).isoformat()
    version = app_version if app_version is not None else config.VERSION

    for predicate in STAMP_PREDICATES:
        data.pop(predicate, None)
        data.pop("dyn:" + predicate[len(_DYN):], None)

    if existing is None:
        data[HAS_CREATED_BY] = user
        data[HAS_CREATED_DATE] = stamp_time
        logger.debug("Creation stamps for a new record (user %s)", user)
    else:
        for predicate in CREATION_STAMPS:
            stored = existing.get(predicate)
            if stored:
                data[predicate] = stored
        data.setdefault(HAS_CREATED_BY, user)
        data.setdefault(HAS_CREATED_DATE, stamp_time)
        data[HAS_MODIFIED_BY] = user
        data[HAS_MODIFIED_DATE] = stamp_time
        logger.debug("Modification stamps for an edit (user %s)", user)
    data[HAS_APP_VERSION] = version
    return data
