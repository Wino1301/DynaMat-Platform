"""
Referential-integrity checks for delete flows — who still points at a URI.

Role
----
Read-only scanner that finds the artefacts which would be left with a
dangling reference if a given entity were deleted.  The GUI delete
surfaces call these helpers to implement the platform's *block + name
the referrer* policy: a test that a calibration trained on, or a
single-seed run that an ensemble aggregates, cannot be deleted until its
dependent is removed first.  The scan walks TTL files directly (both the
syncable and the restricted calibration roots) rather than the in-memory
graph, because a freshly written run may not be reloaded yet and because
the check must see exactly what is on disk.

Ontology Terms
--------------
- ``prov:used`` — calibration *activity* → the ``dyn:SHPBCompression``
  test individuals it trained on (and ``ModelGenerationActivity`` →
  the design it consumed).  A test delete is blocked when any
  calibration activity still lists it here.
- ``prov:hadMember`` — ensemble *parameter card* → its constituent
  single-seed ``dyn:JCParameterCard`` individuals.  A single-seed run
  delete is blocked when an ensemble still lists its card here.
- ``dyn:usedDesign`` — manufacturing / FEA *model instance* → the
  ``dyn:LatticeDesign`` / ``dyn:MonolithicDesign`` it was built from.
  A design delete is blocked when any model still lists it here.

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` — supplies ``safe_delete_path`` /
  ``remove_triple``, the deletion primitives these checks gate.
- :mod:`dynamat.gui.widgets.forms.specimen_form` — blocks a specimen
  delete when one of its tests is still used by a calibration.
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.specimen_selection_page`
  — blocks a single-test delete.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.calibration_launcher_page`
  — blocks a single-seed run delete referenced by an ensemble.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rdflib import Graph, URIRef

from dynamat.config import config

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

PROV = "http://www.w3.org/ns/prov#"
DYN = "https://dynamat.utep.edu/ontology#"
_PROV_USED = URIRef(f"{PROV}used")
_PROV_HAD_MEMBER = URIRef(f"{PROV}hadMember")
_DYN_USED_DESIGN = URIRef(f"{DYN}usedDesign")


@dataclass(frozen=True)
class Referrer:
    """One artefact that references a to-be-deleted URI.

    Attributes
    ----------
    referrer_uri : str
        Subject that holds the dangling-if-deleted link (e.g. the
        calibration activity or the ensemble parameter card).
    file : pathlib.Path
        TTL file the reference was found in — surfaced to the user so
        they know which run to remove first.
    predicate : str
        The linking predicate (``prov:used`` / ``prov:hadMember``).
    target_uri : str
        The referenced URI that blocks the delete.
    """

    referrer_uri: str
    file: Path
    predicate: str
    target_uri: str


def _ttls_under(roots) -> list[Path]:
    """Every ``*.ttl`` under each existing root in *roots* (recursive)."""
    ttls: list[Path] = []
    for root in roots:
        if Path(root).exists():
            ttls.extend(Path(root).rglob("*.ttl"))
    return ttls


def _scan(
    ttls: list[Path],
    predicate: URIRef,
    targets: set[URIRef],
    predicate_label: str,
) -> list[Referrer]:
    """Find every ``?s <predicate> ?o`` triple in *ttls* with ``?o`` in *targets*."""
    if not targets:
        return []
    found: list[Referrer] = []
    for ttl in ttls:
        try:
            g = Graph()
            g.parse(ttl, format="turtle")
        except Exception as e:
            logger.warning(f"reference_check: could not parse {ttl}: {e}")
            continue
        for subject, obj in g.subject_objects(predicate):
            if obj in targets:
                found.append(
                    Referrer(
                        referrer_uri=str(subject),
                        file=ttl,
                        predicate=predicate_label,
                        target_uri=str(obj),
                    )
                )
    return found


def calibrations_using_tests(
    ontology_manager: "OntologyManager", test_uris: set[str]
) -> list[Referrer]:
    """
    Return every calibration activity that lists one of *test_uris* via ``prov:used``.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies namespace resolution.
    test_uris : set of str
        Prefixed or full SHPB-test URIs about to be deleted.

    Returns
    -------
    list of Referrer
        One entry per (activity, blocking test) pair.  Empty when no
        calibration depends on any of the tests.
    """
    ns = ontology_manager.namespace_manager
    targets = {URIRef(str(ns.resolve_prefixed_uri(u))) for u in test_uris if u}
    return _scan(
        _ttls_under(config.calibration_roots()), _PROV_USED, targets, "prov:used",
    )


def ensembles_referencing(
    ontology_manager: "OntologyManager", card_uri: str
) -> list[Referrer]:
    """
    Return every ensemble parameter card listing *card_uri* via ``prov:hadMember``.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies namespace resolution.
    card_uri : str
        Prefixed or full single-seed ``dyn:JCParameterCard`` URI about to
        be deleted.

    Returns
    -------
    list of Referrer
        One entry per ensemble that aggregates the card.  Empty when no
        ensemble depends on it.
    """
    if not card_uri:
        return []
    ns = ontology_manager.namespace_manager
    target = {URIRef(str(ns.resolve_prefixed_uri(card_uri)))}
    return _scan(
        _ttls_under(config.calibration_roots()), _PROV_HAD_MEMBER, target,
        "prov:hadMember",
    )


def models_using_design(
    ontology_manager: "OntologyManager", design_uri: str
) -> list[Referrer]:
    """
    Return every model instance that lists *design_uri* via ``dyn:usedDesign``.

    Scans both manufacturing-batch roots and both specimen roots — a
    design is consumed by manufacturing model bundles under
    ``batches/`` and by specimen FEA models under ``specimens/`` — so a
    design delete is blocked until every model built from it is removed
    first.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies namespace resolution.
    design_uri : str
        Prefixed or full ``dyn:LatticeDesign`` / ``dyn:MonolithicDesign``
        URI about to be deleted.

    Returns
    -------
    list of Referrer
        One entry per model that still references the design.  Empty
        when no model depends on it.
    """
    if not design_uri:
        return []
    ns = ontology_manager.namespace_manager
    target = {URIRef(str(ns.resolve_prefixed_uri(design_uri)))}
    roots = (*config.batches_roots(), *config.specimen_roots())
    return _scan(_ttls_under(roots), _DYN_USED_DESIGN, target, "dyn:usedDesign")
