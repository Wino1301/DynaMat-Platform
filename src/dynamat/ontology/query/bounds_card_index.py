"""Folder-based discovery of versioned parameter-bounds cards.

Role
----
Discovery layer for the versioned bounds cards authored by the bounds
derivation tool.  Cards live in the data repo under
``calibration/<material-slug>/bounds/<MODEL>BOUNDS_<MAT>_<NNN>/``,
sibling to ``single_seed/`` and ``ensemble/`` — each folder holding the
card TTL (``*_bounds_card.ttl``) plus its derivation-activity TTL.
Discovery is a filesystem scan + per-file rdflib parse, following the
run-browser precedent (:mod:`.calibration_browse_queries`), NOT a query
against the session ontology graph: cards are data-repo artefacts, not
T-Box individuals.

The legacy hand-authored cards in ``user_data/individuals/`` remain
resolvable through :meth:`CalibrationExperimentLoader._resolve_bounds`'s
graph walk — old runs' ``dyn:usedJCBounds`` links keep their meaning —
but are deprecated for new runs: when this index finds any live card for
a (material, model family), the folder card wins.

Ontology Terms
--------------
- :class:`dyn:JCParameterBounds` / :class:`dyn:ZAParameterBounds` — card
  classes; which one a card carries decides the model family it serves.
- ``dyn:hasTargetMaterial`` — card → material link (Level 2 only; folder
  cards are always material-specific).
- ``dyn:hasReferenceStrainRate`` — the load-bearing reference rate.
- ``dyn:hasSurfaceTstarRef`` — informational recommended eval slice.
- ``dyn:supersededBy`` / ``dyn:isDeprecated`` — versioning; a card
  carrying either is excluded from new-run selection but still parsed
  (the landing table shows the full chain).
- ``dyn:hasDerivationStrainRange`` / ``StrainRateRange`` / ``TstarRange``
  — the dataset envelope the corridor was fitted over.
- ``dyn:hasCorridorProvenanceFlag`` — per-parameter ``param=source``
  markers (``carried_over`` corridors are not dataset evidence).
- ``prov:wasGeneratedBy`` — card → :class:`dyn:BoundsDerivationActivity`.

Related Modules
---------------
- :mod:`.calibration_experiment_loader` — consumes
  :func:`resolve_active_card` inside ``_resolve_bounds`` so a live folder
  card supersedes the graph walk.
- :mod:`.calibration_browse_queries` — the run-browser filesystem-scan
  precedent this module mirrors (slug rules, per-folder fault isolation).

Public API
----------
- :class:`BoundsCardSummary`
- :func:`list_bounds_cards`
- :func:`resolve_active_card`
- :func:`runs_referencing_card`
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import RDF, Graph, URIRef

from ..card_digest import card_value_digest

logger = logging.getLogger(__name__)

_DYN = "https://dynamat.utep.edu/ontology#"
_QUDT = "http://qudt.org/schema/qudt/"
_PROV = "http://www.w3.org/ns/prov#"

#: Card-class local name per model family — mirrors
#: ``ConstitutiveModel.bounds_class`` without importing the registry
#: (this module must stay importable from the ontology layer).
_FAMILY_BY_CLASS = {
    f"{_DYN}JCParameterBounds": "johnson_cook",
    f"{_DYN}ZAParameterBounds": "zerilli_armstrong",
}


@dataclass
class BoundsCardSummary:
    """One discovered bounds card, parsed from its folder TTL.

    Attributes
    ----------
    card_uri : str
        Full URI of the card individual.
    folder : Path
        The card's derivation folder
        (``.../bounds/JCBOUNDS_SS316_001/``).
    model_family : str
        ``"johnson_cook"`` or ``"zerilli_armstrong"``, from the card's
        RDF class.
    target_material_uri : str
        Full URI of ``dyn:hasTargetMaterial``.
    bounds : dict[str, tuple[float, float]]
        ``param -> (lower, upper)`` corridor, keyed by the bounds-prop
        local names' parameter letters (resolved by the caller against
        ``model.bounds_props``; this summary stores the raw
        ``{prop_local_name: (lo, hi)}`` map).
    edot_ref : float or None
        ``dyn:hasReferenceStrainRate`` numeric value (/s); ``None``
        when the card omits it (quasi-static convention).
    surface_tstar_ref : float or None
        Informational recommended evaluation slice.
    derivation_ranges : dict[str, tuple[float, float]]
        ``axis -> (lo, hi)`` for axes among ``"strain"`` /
        ``"strain_rate"`` / ``"tstar"`` that the card declares.
    superseded_by : str or None
        Successor card URI, when versioned past.
    is_deprecated : bool
        Withdrawn without successor.
    provenance_flags : dict[str, str]
        Parsed ``dyn:hasCorridorProvenanceFlag`` markers,
        ``param -> source`` (e.g. ``{"m": "carried_over"}``).
    generated_by : str or None
        The producing ``dyn:BoundsDerivationActivity`` URI.
    value_digest : str
        The checksum of the card's values as parsed here
        (:func:`~dynamat.ontology.card_digest.card_value_digest`).
    """

    card_uri: str
    folder: Path
    model_family: str
    target_material_uri: str
    bounds: dict = field(default_factory=dict)
    edot_ref: float | None = None
    surface_tstar_ref: float | None = None
    derivation_ranges: dict = field(default_factory=dict)
    superseded_by: str | None = None
    is_deprecated: bool = False
    provenance_flags: dict = field(default_factory=dict)
    generated_by: str | None = None
    value_digest: str = ""

    @property
    def is_live(self) -> bool:
        """Offerable for new runs: neither superseded nor deprecated."""
        return self.superseded_by is None and not self.is_deprecated


def _float_of(graph: Graph, subject, predicate) -> float | None:
    """First object of ``(subject, predicate)`` as float, else ``None``."""
    for obj in graph.objects(subject, predicate):
        try:
            return float(obj)
        except (TypeError, ValueError):
            return None
    return None


def _range_of(graph: Graph, subject, predicate) -> tuple | None:
    """``(qudt:lowerBound, qudt:upperBound)`` of a BNode-valued predicate."""
    lo_p = URIRef(f"{_QUDT}lowerBound")
    hi_p = URIRef(f"{_QUDT}upperBound")
    for node in graph.objects(subject, predicate):
        lo = _float_of(graph, node, lo_p)
        hi = _float_of(graph, node, hi_p)
        if lo is not None and hi is not None:
            return (lo, hi)
    return None


def _parse_card_file(ttl_path: Path) -> BoundsCardSummary | None:
    """Parse one ``*_bounds_card.ttl`` into a summary, or ``None`` on failure.

    Fault isolation matches the run browser: a corrupt card logs a
    WARNING and is dropped — it must not blank the whole table.
    """
    try:
        g = Graph()
        g.parse(ttl_path, format="turtle")
    except Exception as exc:
        logger.warning("Unparseable bounds card %s: %s", ttl_path, exc)
        return None

    card_uri = None
    family = None
    for cls_uri, fam in _FAMILY_BY_CLASS.items():
        for subj in g.subjects(RDF.type, URIRef(cls_uri)):
            card_uri, family = subj, fam
            break
        if card_uri is not None:
            break
    if card_uri is None:
        logger.warning(
            "Bounds card %s declares no JC/ZA ParameterBounds individual",
            ttl_path,
        )
        return None

    target = next(
        iter(g.objects(card_uri, URIRef(f"{_DYN}hasTargetMaterial"))), None,
    )
    if target is None:
        logger.warning("Bounds card %s has no dyn:hasTargetMaterial", ttl_path)
        return None

    # Corridors: every dyn:has* predicate whose object carries
    # qudt:lowerBound + upperBound, EXCEPT the derivation-range triple
    # names.  Keyed by predicate local name; the caller maps to
    # parameter letters via model.bounds_props.
    non_corridor = {
        f"{_DYN}hasDerivationStrainRange",
        f"{_DYN}hasDerivationStrainRateRange",
        f"{_DYN}hasDerivationTstarRange",
    }
    corridors: dict = {}
    for pred in set(g.predicates(card_uri, None)):
        p = str(pred)
        if not p.startswith(_DYN) or p in non_corridor:
            continue
        rng = _range_of(g, card_uri, pred)
        if rng is not None:
            corridors[p.rsplit("#", 1)[-1]] = rng

    # Reference strain rate: point QuantityValue BNode with numericValue.
    edot_ref = None
    for node in g.objects(card_uri, URIRef(f"{_DYN}hasReferenceStrainRate")):
        edot_ref = _float_of(g, node, URIRef(f"{_QUDT}numericValue"))

    ranges: dict = {}
    for axis, local in (
        ("strain", "hasDerivationStrainRange"),
        ("strain_rate", "hasDerivationStrainRateRange"),
        ("tstar", "hasDerivationTstarRange"),
    ):
        rng = _range_of(g, card_uri, URIRef(f"{_DYN}{local}"))
        if rng is not None:
            ranges[axis] = rng

    flags: dict = {}
    for obj in g.objects(card_uri, URIRef(f"{_DYN}hasCorridorProvenanceFlag")):
        raw = str(obj)
        if "=" in raw:
            key, _, src = raw.partition("=")
            flags[key.strip()] = src.strip()

    superseded = next(
        iter(g.objects(card_uri, URIRef(f"{_DYN}supersededBy"))), None,
    )
    deprecated_lit = next(
        iter(g.objects(card_uri, URIRef(f"{_DYN}isDeprecated"))), None,
    )
    generated_by = next(
        iter(g.objects(card_uri, URIRef(f"{_PROV}wasGeneratedBy"))), None,
    )

    return BoundsCardSummary(
        card_uri=str(card_uri),
        folder=ttl_path.parent,
        model_family=family,
        target_material_uri=str(target),
        bounds=corridors,
        edot_ref=edot_ref,
        surface_tstar_ref=_float_of(
            g, card_uri, URIRef(f"{_DYN}hasSurfaceTstarRef"),
        ),
        derivation_ranges=ranges,
        superseded_by=str(superseded) if superseded is not None else None,
        is_deprecated=(
            str(deprecated_lit).lower() == "true"
            if deprecated_lit is not None else False
        ),
        provenance_flags=flags,
        generated_by=str(generated_by) if generated_by is not None else None,
        value_digest=card_value_digest(g, card_uri) or "",
    )


def list_bounds_cards(
    calibration_roots: Iterable[Path],
    material_slug: str,
    material_uri: str,
    model_family: str | None = None,
) -> list[BoundsCardSummary]:
    """Discover every bounds card on disk for a material.

    Walks ``<root>/<slug>/bounds/*/`` across all calibration roots (the
    syncable tree plus the restricted export-controlled twin), parsing
    each folder's ``*_bounds_card.ttl``.  Cards whose
    ``dyn:hasTargetMaterial`` does not match ``material_uri`` are
    skipped — defensive, same rationale as the run browser: the tree is
    keyed by slug, but a manual copy could plant a foreign card.

    Parameters
    ----------
    calibration_roots : iterable of Path
        Calibration tree roots (``Config.CALIBRATION_DIR`` and, when it
        exists, the restricted twin).
    material_slug : str
        On-disk material directory name (e.g. ``"SS316"``).
    material_uri : str
        Full material URI the cards must target.
    model_family : str or None, optional
        ``"johnson_cook"`` / ``"zerilli_armstrong"`` to filter; ``None``
        returns both families (the landing table view).

    Returns
    -------
    list[BoundsCardSummary]
        Sorted by folder name — the ``_NNN`` suffix makes that
        chronological, so the last live entry is the newest card.
    """
    summaries: list[BoundsCardSummary] = []
    for root in calibration_roots:
        bounds_root = Path(root) / material_slug / "bounds"
        if not bounds_root.is_dir():
            continue
        for folder in sorted(bounds_root.iterdir()):
            if not folder.is_dir():
                continue
            ttls = sorted(folder.glob("*_bounds_card.ttl"))
            if not ttls:
                logger.debug("No bounds-card TTL in %s", folder)
                continue
            summary = _parse_card_file(ttls[0])
            if summary is None:
                continue
            if summary.target_material_uri != material_uri:
                logger.warning(
                    "Bounds card %s targets %s, not %s — skipped",
                    summary.card_uri, summary.target_material_uri,
                    material_uri,
                )
                continue
            if model_family is not None and summary.model_family != model_family:
                continue
            summaries.append(summary)
    return summaries


def runs_referencing_card(
    calibration_roots: Iterable[Path],
    material_slug: str,
    card_uri: str,
) -> list[str]:
    """Run folders whose activity links *card_uri* as its bounds card.

    The deletion guard for the landing table: a card that any run's
    ``dyn:usedJCBounds`` / ``dyn:usedZABounds`` points at is
    load-bearing provenance — past runs' links must keep resolving
    forever, so such a card is superseded or deprecated, never deleted.
    Scans the material's ``single_seed/`` and ``ensemble/`` trees
    across the calibration roots, parsing each run's
    ``*_calibration_activity.ttl``; an unparseable file is skipped with
    a WARNING (it cannot testify either way — same fault isolation as
    card discovery).

    Parameters
    ----------
    calibration_roots : iterable of Path
        Calibration tree roots (``Config.CALIBRATION_DIR`` and, when it
        exists, the restricted twin).
    material_slug : str
        On-disk material directory name (e.g. ``"SS316"``).
    card_uri : str
        The bounds-card URI to search for.

    Returns
    -------
    list[str]
        Referencing run-folder names, sorted; empty when the card is
        safe to delete.
    """
    used_preds = (
        URIRef(f"{_DYN}usedJCBounds"),
        URIRef(f"{_DYN}usedZABounds"),
    )
    target = URIRef(card_uri)
    referrers: list[str] = []
    for root in calibration_roots:
        for shape in ("single_seed", "ensemble"):
            shape_root = Path(root) / material_slug / shape
            if not shape_root.is_dir():
                continue
            for run_dir in sorted(shape_root.iterdir()):
                if not run_dir.is_dir():
                    continue
                for ttl in sorted(run_dir.glob("*_calibration_activity.ttl")):
                    try:
                        g = Graph()
                        g.parse(ttl, format="turtle")
                    except Exception as exc:
                        logger.warning(
                            "Unparseable activity %s: %s", ttl, exc,
                        )
                        continue
                    if any(
                        next(g.subjects(pred, target), None) is not None
                        for pred in used_preds
                    ):
                        referrers.append(run_dir.name)
                        break
    return sorted(set(referrers))


def resolve_active_card(
    calibration_roots: Iterable[Path],
    material_slug: str,
    material_uri: str,
    model_family: str,
) -> BoundsCardSummary | None:
    """The card a NEW run should consume: newest live card, or ``None``.

    "Live" means neither ``dyn:supersededBy`` nor ``dyn:isDeprecated``.
    ``None`` sends the caller down the legacy graph walk
    (:meth:`CalibrationExperimentLoader._resolve_bounds`), which still
    serves the hand-authored individuals and the Level-1 fallbacks —
    the folder index only takes over once a versioned card exists.

    Parameters
    ----------
    calibration_roots : iterable of Path
        Calibration tree roots (``Config.CALIBRATION_DIR`` and, when it
        exists, the restricted twin).
    material_slug : str
        On-disk material directory name (e.g. ``"SS316"``).
    material_uri : str
        Full material URI the card must target.
    model_family : str
        ``"johnson_cook"`` / ``"zerilli_armstrong"``.

    Returns
    -------
    BoundsCardSummary or None
        The newest live card, or ``None`` when no versioned card exists
        — which sends the caller down the legacy graph walk.
    """
    live = [
        c for c in list_bounds_cards(
            calibration_roots, material_slug, material_uri, model_family,
        )
        if c.is_live
    ]
    return live[-1] if live else None
