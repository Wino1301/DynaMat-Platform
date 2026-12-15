"""
Export-control routing — material flag lookup and restricted-root path selection.

Role
----
Single source of truth for the platform's export-control boundary.  A
material flagged ``dyn:isExportControlled true`` routes its individual,
its specimens, and its calibration runs into the local-only restricted
data tree (``Config.RESTRICTED_DATA_DIR``) instead of the syncable
``Config.USER_DATA_DIR``.  Writers call the ``*_root_for_material``
helpers here at save time; readers union both roots via
``Config.specimen_roots()`` / ``Config.calibration_roots()`` /
``Config.individuals_roots()`` and need nothing from this module.

The restricted tree is a sibling of the syncable tree on purpose: the
git/sync boundary and the export-control boundary are the same
filesystem boundary, so the (future) SyncManager cannot commit
restricted data even in the presence of ignore-rule bugs.

Ontology Terms
--------------
- ``dyn:isExportControlled`` — boolean flag on ``dyn:Material``
  (material_class.ttl); the routing root for everything here.
- ``dyn:hasMaterialCode`` — read by :func:`controlled_material_codes`
  (for the boundary validator) and :func:`export_controlled_names` to match
  specimen names (``DYNML-{code}-{NNNNN}``) against controlled materials.
- ``dyn:hasMaterial`` / ``dyn:hasDesignMaterial`` /
  ``dyn:hasPhase1Material`` / ``dyn:hasPhase2Material`` — the one-hop
  material links walked (predicate-agnostically) by
  :func:`references_export_controlled_material` for derived artifacts
  anchored on batches, designs, and phase descriptions.

Related Modules
---------------
- :mod:`dynamat.config` — owns the open/restricted directory pairs.
- :mod:`dynamat.gui.widgets.forms.specimen_form` — routes specimen
  bundles through :func:`specimens_root_for_material`.
- :mod:`dynamat.ontology.catalog` — routes catalog individual files
  through :func:`individuals_dir_for_flag` (the catalog editor and
  ``dynamat catalog`` both save through it).
- :mod:`dynamat.ontology.consensus.consensus_runner` — routes consensus
  writes for flagged entries to the restricted individuals file
  (through :mod:`dynamat.ontology.catalog`).
- :mod:`dynamat.gui.widgets.plotting` — a plot's data export warns with
  :func:`export_controlled_names` when a plotted material is flagged.
- ``tools/validate_export_boundary.py`` — standalone leak check over
  the syncable tree; consumes :func:`controlled_material_uris` /
  :func:`controlled_material_codes`.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from rdflib import Literal, URIRef

from dynamat.config import config
from dynamat.sync.specimen_ids import SPECIMEN_ID_PREFIX

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

_EXPORT_CONTROLLED_PREFIXED = "dyn:isExportControlled"
_MATERIAL_CODE_PREFIXED = "dyn:hasMaterialCode"


def is_material_export_controlled(
    ontology_manager: "OntologyManager", material_uri: str
) -> bool:
    """
    Return ``True`` when *material_uri* carries ``dyn:isExportControlled true``.

    Direct graph lookup (no SPARQL) — the flag is a functional boolean
    datatype property, so a single ``graph.value`` call suffices.  Any
    absent, non-literal, or falsy value reads as not-controlled, which
    is the safe default for routing: unrestricted data lands in the
    syncable tree exactly as it did before the flag existed.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies the loaded graph and namespace
        resolution.
    material_uri : str
        Prefixed (``dyn:FakeAlloy``) or full material URI.

    Returns
    -------
    bool
        ``True`` only for an explicit boolean-true flag value.
    """
    if not material_uri:
        return False
    ns = ontology_manager.namespace_manager
    subject = ns.resolve_prefixed_uri(material_uri)
    predicate = ns.resolve_prefixed_uri(_EXPORT_CONTROLLED_PREFIXED)
    value = ontology_manager.graph.value(subject, predicate)
    if isinstance(value, Literal):
        return bool(value.toPython())
    return False


def specimens_root_for_material(
    ontology_manager: "OntologyManager", material_uri: str | None
) -> Path:
    """
    Return the specimen root a new bundle for *material_uri* must land in.

    Restricted root when the material is flagged; the syncable
    ``Config.SPECIMENS_DIR`` otherwise (including when *material_uri*
    is ``None`` — a specimen with no material yet cannot be controlled).

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology, used to read the material's control flag.
    material_uri : str or None
        The specimen's material, or ``None`` when not yet assigned.

    Returns
    -------
    pathlib.Path
        ``Config.RESTRICTED_SPECIMENS_DIR`` when controlled, otherwise
        ``Config.SPECIMENS_DIR``.

    See Also
    --------
    dynamat.config.Config.resolve_specimen_dir : existence-based
        resolution for specimens that already have a folder.
    """
    if material_uri and is_material_export_controlled(ontology_manager, material_uri):
        return config.RESTRICTED_SPECIMENS_DIR
    return config.SPECIMENS_DIR


def calibration_root_for_material(
    ontology_manager: "OntologyManager", material_uri: str | None
) -> Path:
    """
    Return the calibration root a new run for *material_uri* must land in.

    Restricted root when the material is flagged; the syncable
    ``Config.CALIBRATION_DIR`` otherwise.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology, used to read the material's control flag.
    material_uri : str or None
        The run's target material, or ``None``.

    Returns
    -------
    pathlib.Path
        ``Config.RESTRICTED_CALIBRATION_DIR`` when controlled, otherwise
        ``Config.CALIBRATION_DIR``.
    """
    if material_uri and is_material_export_controlled(ontology_manager, material_uri):
        return config.RESTRICTED_CALIBRATION_DIR
    return config.CALIBRATION_DIR


def references_export_controlled_material(
    ontology_manager: "OntologyManager", uri: str | None
) -> bool:
    """
    Return ``True`` when *uri* is, or links one hop to, a controlled material.

    Covers the indirect-material individuals that anchor derived
    artifacts: a ``dyn:PhaseDescription`` (links via
    ``dyn:hasPhase1Material`` / ``dyn:hasPhase2Material``), a
    ``dyn:SpecimenBatchID`` (links via ``dyn:hasMaterial``), or any
    future individual that references materials by object property.
    The walk is deliberately predicate-agnostic — every URI-valued
    object one hop from *uri* is flag-checked — so a new material link
    property is covered without touching this module.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager; supplies the loaded graph (restricted
        individuals included) and namespace resolution.
    uri : str or None
        Prefixed or full URI of the individual (or material) to check.
        ``None`` / empty reads as not-controlled.

    Returns
    -------
    bool
        ``True`` when *uri* itself is flagged or any directly linked
        URI is a flagged material.
    """
    if not uri:
        return False
    if is_material_export_controlled(ontology_manager, uri):
        return True
    ns = ontology_manager.namespace_manager
    subject = ns.resolve_prefixed_uri(uri)
    for obj in ontology_manager.graph.objects(subject, None):
        if isinstance(obj, URIRef) and is_material_export_controlled(
            ontology_manager, str(obj)
        ):
            return True
    return False


def lattice_designs_root_for_materials(
    ontology_manager: "OntologyManager", material_uris: "list[str | None]"
) -> Path:
    """
    Return the design root a new geometry design must land in.

    Restricted root when ANY of *material_uris* is (or one-hop links
    to) a controlled material — a lattice design passes its
    ``dyn:hasPhaseDescription`` URI here, a monolithic design its
    ``dyn:hasDesignMaterial`` URI.  Falsy entries are skipped.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology, used to resolve each material and its one-hop links.
    material_uris : list of (str or None)
        Candidate material URIs; a single controlled entry restricts the
        whole design. Falsy entries are skipped.

    Returns
    -------
    pathlib.Path
        The restricted design root when any entry is controlled,
        otherwise the syncable one.
    """
    for uri in material_uris:
        if uri and references_export_controlled_material(ontology_manager, uri):
            return config.RESTRICTED_LATTICE_DESIGNS_DIR
    return config.LATTICE_DESIGNS_DIR


def batches_root_for_batch(
    ontology_manager: "OntologyManager", batch_uri: str | None
) -> Path:
    """
    Return the batch root a new model bundle for *batch_uri* must land in.

    Restricted root when the ``dyn:SpecimenBatchID`` individual links
    (via ``dyn:hasMaterial``, one hop) to a controlled material.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology, used to follow the batch's ``dyn:hasMaterial``.
    batch_uri : str or None
        The batch the bundle belongs to, or ``None``.

    Returns
    -------
    pathlib.Path
        ``Config.RESTRICTED_BATCHES_DIR`` when the batch's material is
        controlled, otherwise ``Config.BATCHES_DIR``.
    """
    if batch_uri and references_export_controlled_material(ontology_manager, batch_uri):
        return config.RESTRICTED_BATCHES_DIR
    return config.BATCHES_DIR


def individuals_dir_for_flag(export_controlled: bool) -> Path:
    """
    Return the user-individuals directory for a catalog entry being saved.

    Takes the flag value directly (not a URI) because at material
    *creation* time the individual does not exist in the graph yet —
    the checkbox state in the form is the only source.

    Parameters
    ----------
    export_controlled : bool
        The ``dyn:isExportControlled`` checkbox state from the form.

    Returns
    -------
    Path
        ``Config.RESTRICTED_INDIVIDUALS_DIR`` when flagged, else
        ``Config.USER_INDIVIDUALS_DIR``.
    """
    if export_controlled:
        return config.RESTRICTED_INDIVIDUALS_DIR
    return config.USER_INDIVIDUALS_DIR


def controlled_material_uris(ontology_manager: "OntologyManager") -> list[str]:
    """
    Return the full URI of every material flagged ``dyn:isExportControlled true``.

    Returns
    -------
    list of str
        Full URIs, sorted for stable output.  Empty when no material
        is flagged (the expected steady state for most labs).
    """
    ns = ontology_manager.namespace_manager
    predicate = ns.resolve_prefixed_uri(_EXPORT_CONTROLLED_PREFIXED)
    uris = {
        str(subject)
        for subject, value in ontology_manager.graph.subject_objects(predicate)
        if isinstance(value, Literal) and bool(value.toPython())
    }
    return sorted(uris)


def controlled_material_codes(ontology_manager: "OntologyManager") -> list[str]:
    """
    Return the ``dyn:hasMaterialCode`` of every flagged material.

    Used by the boundary validator to match specimen folder names
    (``DYNML-{code}-{NNNNN}``) in the syncable tree against controlled
    materials.  Flagged materials without a code are skipped with a
    warning — they cannot mint specimen IDs anyway.

    Returns
    -------
    list of str
        Material codes, sorted for stable output.
    """
    ns = ontology_manager.namespace_manager
    code_predicate = ns.resolve_prefixed_uri(_MATERIAL_CODE_PREFIXED)
    codes: set[str] = set()
    for uri in controlled_material_uris(ontology_manager):
        code = ontology_manager.graph.value(URIRef(uri), code_predicate)
        if code is None:
            logger.warning(
                f"Export-controlled material {uri} has no dyn:hasMaterialCode; "
                f"folder-name matching cannot cover it"
            )
            continue
        codes.add(str(code))
    return sorted(codes)


def export_controlled_names(
    ontology_manager: "OntologyManager",
    uris: Iterable[str | None] = (),
    specimens: Iterable[str | None] = (),
) -> list[str]:
    """
    Name the export-controlled materials behind some displayed data.

    For telling the user, not for routing: a plot warns with it before its
    data is written to a file of the user's choice.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology, used to read the flags.
    uris : iterable of (str or None), optional
        Materials, or individuals that link to one (see
        :func:`references_export_controlled_material`).
    specimens : iterable of (str or None), optional
        Specimen IDs or their URI local names (``DYNML_{code}_{NNNN}``), or
        names that start with one, such as a data file's.

    Returns
    -------
    list of str
        Local names of the controlled *uris*, then of the materials of
        the controlled *specimens*, each once; empty when nothing is
        controlled.
    """
    ns = ontology_manager.namespace_manager
    names = [ns.extract_local_name(uri) for uri in uris
             if references_export_controlled_material(ontology_manager, uri)]
    ids = tuple(name.replace("_", "-") for name in specimens if name)
    if ids:
        code_predicate = ns.resolve_prefixed_uri(_MATERIAL_CODE_PREFIXED)
        for uri in controlled_material_uris(ontology_manager):
            code = ontology_manager.graph.value(URIRef(uri), code_predicate)
            prefix = f"{SPECIMEN_ID_PREFIX}-{code}-".replace("_", "-")
            if code is not None and any(i.startswith(prefix) for i in ids):
                names.append(ns.extract_local_name(uri))
    return list(dict.fromkeys(names))
