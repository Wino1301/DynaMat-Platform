"""
Specimen listing + sim-readiness rows for the FEA Batch Runner.

Role
----
The pure (Qt-free) data layer behind the FEA Batch Runner table. Lists
the specimens in scope (a manufacturing batch, or every specimen on disk)
and runs each through :func:`...mechanical.shpb.sim.resolve_specimen_sim_inputs`
to produce a flat :class:`ReadinessRow` per specimen — the mesh / card /
parquet checkmarks plus the blocking-issue verdict the table renders and
the run gate consults. Keeping this Qt-free makes the readiness logic
unit-testable without a ``QApplication``.

Ontology Terms
--------------
- ``dyn:hasSpecimenBatchID`` — resolves a manufacturing batch to the
  specimens in scope

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.resolver` — the per-specimen verdict
- :mod:`dynamat.gui.widgets.analysis.shpb_sim.fea_batch_runner_widget` —
  the Qt consumer that renders these rows
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .....mechanical.shpb.sim import resolve_specimen_sim_inputs

if TYPE_CHECKING:
    from pathlib import Path

    from .....ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

_SPECIMEN_BATCH_CLASS = "https://dynamat.utep.edu/ontology#SpecimenBatchID"


@dataclass(frozen=True)
class ReadinessRow:
    """
    One specimen's sim-readiness, flattened for the runner table.

    Attributes
    ----------
    specimen_id : str
        Specimen folder id (e.g. ``DYNML-SS316-0001``).
    material : str
        Material display name, or ``"?"`` when unresolved.
    has_mesh_sets : bool
        Mesh k-file carries the P3 boundary sets.
    mesh_source : str or None
        ``"specimen"`` (per-specimen override), ``"batch"`` (shared
        batch-level mesh), or ``None`` when no mesh resolved.
    has_card : bool
        An active calibration card resolved into a deck-ready spec.
    has_processed : bool
        The processed CSV the incident velocity is read from is present.
    is_ready : bool
        No blocking issue — the specimen can be solved.
    verdict : str
        ``"Ready"``, ``"Ready, outside the card's ranges"`` (see
        *range_warnings*), or a short summary of the blocking issue(s).
    card_run_name : str or None
        Run folder name of the active card (e.g. ``PINN_SS316_003``), so
        the table names *which* calibration the specimen will be solved
        with rather than only flagging that one exists. ``None`` when no
        active card resolved — the Model Browser's Set Active action is
        what puts one there.
    issues, warnings : list of str
        The resolver's blocking issues / non-blocking notes.
    range_warnings : list of str
        Where the deck's loading signal leaves the card's ranges (also in
        *warnings*); it warns, it does not block.
    """

    specimen_id: str
    material: str
    has_mesh_sets: bool
    mesh_source: str | None
    has_card: bool
    has_processed: bool
    is_ready: bool
    verdict: str
    card_run_name: str | None = None
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    range_warnings: list[str] = field(default_factory=list)


#: Verdict of a ready specimen whose deck would leave its card's ranges.
_READY_OUT_OF_RANGE = "Ready, outside the card's ranges"


def _specimen_dirs() -> list["Path"]:
    """Every ``DYNML-*`` specimen folder across the specimen roots."""
    from pathlib import Path  # local: keep module import-light

    from dynamat.config import config

    dirs: list[Path] = []
    for root in config.specimen_roots():
        if root.is_dir():
            dirs += [
                p for p in root.iterdir()
                if p.is_dir() and p.name.startswith("DYNML-")
            ]
    return dirs


def _specimen_batch_uri(specimen_dir: "Path") -> str | None:
    """Read ``dyn:hasSpecimenBatchID`` (full URI) from a specimen TTL."""
    from rdflib import Graph, Namespace, URIRef

    dyn = Namespace("https://dynamat.utep.edu/ontology#")
    ttl = next(specimen_dir.glob("*_specimen.ttl"), None)
    if ttl is None:
        return None
    try:
        g = Graph().parse(ttl, format="turtle")
    except Exception as exc:
        logger.warning("Could not parse %s: %s", ttl, exc)
        return None
    for _, _, obj in g.triples((None, dyn.hasSpecimenBatchID, None)):
        if isinstance(obj, URIRef):
            return str(obj)
    return None


def list_specimen_ids(om: "OntologyManager", batch_uri: str | None) -> list[str]:
    """
    Specimen folder ids in scope, sorted.

    Always scans the specimen roots on disk for ``DYNML-*`` folders
    (specimens are user data, not loaded into the central ontology graph,
    so a central-graph SPARQL query would find none). When *batch_uri* is
    given, each specimen's ``dyn:hasSpecimenBatchID`` is read from its TTL
    and only matching specimens are kept; ``None`` returns every specimen.

    Parameters
    ----------
    om : OntologyManager
        Used to resolve a prefixed *batch_uri* to its full form.
    batch_uri : str or None
        SpecimenBatchID URI (prefixed or full) to filter by, or ``None``
        for all specimens.

    Returns
    -------
    list[str]
        Sorted specimen folder ids.
    """
    dirs = _specimen_dirs()
    if batch_uri is None:
        return sorted(p.name for p in dirs)

    try:
        target = str(om.namespace_manager.resolve_prefixed_uri(batch_uri))
    except Exception:
        target = batch_uri
    return sorted(
        p.name for p in dirs if _specimen_batch_uri(p) == target
    )


def build_readiness_rows(
    om: "OntologyManager", specimen_ids: list[str],
) -> list[ReadinessRow]:
    """
    Resolve each specimen id into a :class:`ReadinessRow`.

    One :func:`resolve_specimen_sim_inputs` call per id; a resolver that
    raises is captured as a non-ready row carrying the error so one bad
    specimen never blanks the whole table.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology, passed through to the resolver.
    specimen_ids : list of str
        Specimen local names, in the order the table should show them.

    Returns
    -------
    list of ReadinessRow
        One row per input id, order preserved. A row whose resolver
        raised carries ``is_ready=False`` and the exception text in
        ``verdict`` rather than being dropped.
    """
    rows: list[ReadinessRow] = []
    for sid in specimen_ids:
        try:
            r = resolve_specimen_sim_inputs(om, sid)
        except Exception as exc:  # noqa: BLE001 - surface as a non-ready row
            logger.warning("Resolver failed for %s: %s", sid, exc)
            rows.append(ReadinessRow(
                specimen_id=sid, material="?", has_mesh_sets=False,
                mesh_source=None, has_card=False, has_processed=False,
                is_ready=False, verdict=f"resolver error: {exc}",
                issues=[str(exc)],
            ))
            continue
        if r.is_ready:
            verdict = _READY_OUT_OF_RANGE if r.range_warnings else "Ready"
        elif r.issues:
            verdict = r.issues[0] if len(r.issues) == 1 else (
                f"{r.issues[0]} (+{len(r.issues) - 1} more)"
            )
        else:
            verdict = "Not ready"
        rows.append(ReadinessRow(
            specimen_id=sid,
            material=r.material_name or "?",
            has_mesh_sets=r.mesh_has_boundary_sets,
            mesh_source=r.mesh_source,
            has_card=r.material_spec is not None,
            has_processed=r.processed_csv is not None,
            is_ready=r.is_ready,
            verdict=verdict,
            card_run_name=r.card_run_name,
            issues=list(r.issues),
            warnings=list(r.warnings),
            range_warnings=list(r.range_warnings),
        ))
    return rows
