"""
Referential-integrity checks for delete flows — who still points at a URI.

Role
----
Read-only guards that find the artefacts which would be left with a
dangling reference if a given entity were deleted.  The GUI delete
surfaces call these helpers to implement the platform's *block + name
the referrer* policy: a test that a calibration trained on, a
single-seed run that an ensemble aggregates, or a design a model was
built from cannot be deleted until its dependent is removed first.

The guards read the TTL files on disk (both the syncable and the
restricted roots), not the in-memory ontology graph, through the shared
:class:`~dynamat.ontology.query.reference_index.ReferenceIndex` that
:meth:`OntologyManager.get_reference_index` keeps per root set.  Every
lookup re-stats the roots and re-parses only files whose
``(st_mtime_ns, st_size)`` changed, so the answer always reflects disk:
a run written headlessly (PINN ensemble runner, classical-fit writer),
a sync pull from the Gitea hub, and a file deleted a moment ago are all
seen on the next call without any writer signalling the manager.  The
first lookup per root set parses the tree once; later lookups on an
unchanged tree cost a stat pass.

Ontology Terms
--------------
- ``prov:wasInformedBy`` / ``prov:used`` — calibration *activity* → the
  ``dyn:SHPBCompression`` tests it rests on (runs written before
  2026-12-19 have the second).  A test delete is blocked when any
  calibration activity still names it by either.
- ``prov:hadMember`` — ensemble *parameter card* → its constituent
  single-seed ``dyn:JCParameterCard`` individuals.  A single-seed run
  delete is blocked when an ensemble still lists its card here.
- ``prov:wasDerivedFrom`` / ``prov:used`` — a forked or continued run's
  card → its parent's card; a simulation → the card it ran on.  A run
  is not renumbered into a slot whose card one of these still names.
- ``dyn:usedDesign`` — manufacturing / FEA *model instance* → the
  ``dyn:LatticeDesign`` / ``dyn:MonolithicDesign`` it was built from.
  A design delete is blocked when any model still lists it here.

Related Modules
---------------
- :mod:`dynamat.ontology.query.reference_index` — the mtime-refreshed
  reverse-reference index these guards look up; defines
  :class:`Referrer` (re-exported here).
- :mod:`dynamat.gui.parsers.rdf_core` — supplies ``safe_delete_path`` /
  ``remove_triple``, the deletion primitives these checks gate.
- :mod:`dynamat.gui.widgets.forms.specimen_form` — blocks a specimen
  delete when one of its tests is still used by a calibration.
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.specimen_selection_page`
  — blocks a single-test delete.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.calibration_launcher_page`
  — blocks a single-seed run delete referenced by an ensemble, one run
  or a whole multi-row selection at a time.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.run_renumber`
  — refuses to overwrite a run slot an ensemble still lists, or to give
  a run a card name a parent link or a simulation still holds.
- :mod:`dynamat.gui.widgets.lattice.design_form_widget` — blocks a
  design delete while a model still lists it via ``dyn:usedDesign``.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from dynamat.config import config

from .reference_index import (
    DYN_USED_DESIGN,
    PROV_HAD_MEMBER,
    PROV_USED,
    PROV_WAS_DERIVED_FROM,
    PROV_WAS_INFORMED_BY,
    Referrer,
)

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

__all__ = [
    "Referrer",
    "calibrations_using_tests",
    "ensembles_referencing",
    "ensembles_referencing_any",
    "models_using_design",
    "runs_naming_cards",
]


def calibrations_using_tests(
    ontology_manager: "OntologyManager", test_uris: set[str]
) -> list[Referrer]:
    """
    Return every calibration activity that rests on one of *test_uris*.

    ``prov:wasInformedBy``, or ``prov:used`` in a run written before
    2026-12-19.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies namespace resolution and the shared
        reference index (:meth:`OntologyManager.get_reference_index`).
    test_uris : set of str
        Prefixed or full SHPB-test URIs about to be deleted.

    Returns
    -------
    list of Referrer
        One entry per (activity, blocking test) pair.  Empty when no
        calibration depends on any of the tests.
    """
    ns = ontology_manager.namespace_manager
    targets = {ns.resolve_prefixed_uri(u) for u in test_uris if u}
    index = ontology_manager.get_reference_index(config.calibration_roots())
    return index.referrers(PROV_WAS_INFORMED_BY, targets) + index.referrers(PROV_USED, targets)


def ensembles_referencing(
    ontology_manager: "OntologyManager", card_uri: str
) -> list[Referrer]:
    """
    Return every ensemble parameter card listing *card_uri* via ``prov:hadMember``.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies namespace resolution and the shared
        reference index (:meth:`OntologyManager.get_reference_index`).
    card_uri : str
        Prefixed or full single-seed ``dyn:JCParameterCard`` URI about to
        be deleted.

    Returns
    -------
    list of Referrer
        One entry per ensemble that aggregates the card.  Empty when no
        ensemble depends on it.

    See Also
    --------
    ensembles_referencing_any : Same check over a set of cards in one lookup.
    """
    if not card_uri:
        return []
    return ensembles_referencing_any(ontology_manager, [card_uri])


def ensembles_referencing_any(
    ontology_manager: "OntologyManager", card_uris: Iterable[str]
) -> list[Referrer]:
    """
    Return every ensemble card listing *any* of *card_uris* via ``prov:hadMember``.

    Batched counterpart to :func:`ensembles_referencing`, for the
    multi-run delete on the calibration Model Browser and the renumber
    pre-flight.  Each lookup pays one stat pass over the calibration
    roots (see :class:`~dynamat.ontology.query.reference_index.ReferenceIndex`),
    so a selection is checked in one call rather than one per run.
    ``target_uri`` on each returned :class:`Referrer` says which card
    that referrer holds, so the caller can still attribute a blocker to
    a specific run.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies namespace resolution and the shared
        reference index (:meth:`OntologyManager.get_reference_index`).
    card_uris : Iterable of str
        Prefixed or full single-seed parameter-card URIs about to be
        deleted.  Empty strings are skipped.

    Returns
    -------
    list of Referrer
        One entry per (ensemble, blocking card) pair.  Empty when no
        ensemble depends on any of them.
    """
    ns = ontology_manager.namespace_manager
    targets = {ns.resolve_prefixed_uri(u) for u in card_uris if u}
    return ontology_manager.get_reference_index(
        config.calibration_roots()
    ).referrers(PROV_HAD_MEMBER, targets)


def runs_naming_cards(
    ontology_manager: "OntologyManager", card_uris: Iterable[str]
) -> list[Referrer]:
    """
    Return every record that names one of *card_uris* as its parent or as an input.

    A forked or continued run's card names its parent's card with
    ``prov:wasDerivedFrom``; a simulation, or any other activity, names
    the card it ran on with ``prov:used``.  Ensemble membership
    (``prov:hadMember``) is :func:`ensembles_referencing_any`'s.  The
    renumber pre-flight asks this of the card URI a run would take: a
    name still held by such a link, even one whose run is gone, must not
    be given to another run.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies namespace resolution and the shared
        reference indexes (:meth:`OntologyManager.get_reference_index`).
    card_uris : Iterable of str
        Prefixed or full parameter-card URIs.  Empty strings are skipped.

    Returns
    -------
    list of Referrer
        One entry per (record, card) pair: parent links first, then
        inputs.  Empty when nothing names any of the cards.

    Notes
    -----
    The calibration roots answer both links.  Simulation bundles live
    under the specimen and batch roots, which answer ``prov:used``
    through the index :func:`models_using_design` shares, so the first
    lookup of a session parses the specimen tree.
    """
    ns = ontology_manager.namespace_manager
    targets = {ns.resolve_prefixed_uri(u) for u in card_uris if u}
    if not targets:
        return []
    calibration = ontology_manager.get_reference_index(config.calibration_roots())
    simulations = ontology_manager.get_reference_index(
        (*config.batches_roots(), *config.specimen_roots())
    )
    return (
        calibration.referrers(PROV_WAS_DERIVED_FROM, targets)
        + calibration.referrers(PROV_USED, targets)
        + simulations.referrers(PROV_USED, targets)
    )


def models_using_design(
    ontology_manager: "OntologyManager", design_uri: str
) -> list[Referrer]:
    """
    Return every model instance that lists *design_uri* via ``dyn:usedDesign``.

    Looks across both manufacturing-batch roots and both specimen roots
    — a design is consumed by manufacturing model bundles under
    ``batches/`` and by specimen FEA models under ``specimens/`` — so a
    design delete is blocked until every model built from it is removed
    first.  The specimen roots hold the large SHPB test TTLs, so the
    first lookup of a session is the expensive one; later lookups
    re-parse only changed files.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies namespace resolution and the shared
        reference index (:meth:`OntologyManager.get_reference_index`).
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
    target = {ns.resolve_prefixed_uri(design_uri)}
    roots = (*config.batches_roots(), *config.specimen_roots())
    return ontology_manager.get_reference_index(roots).referrers(
        DYN_USED_DESIGN, target,
    )
