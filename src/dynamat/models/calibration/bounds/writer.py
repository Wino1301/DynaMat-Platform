"""Writer: derivation folder for a versioned bounds card.

Role
----
Serialises one bounds derivation into its folder under
``calibration/<material-slug>/bounds/<PREFIX>BOUNDS_<MAT>_<NNN>/``:

- ``<Card>_bounds_card.ttl`` — the versioned card individual.  Its shape
  is pinned by ``tests/ontology/query/test_bounds_card_index.py`` (the
  discovery contract): corridors as ``dyn:BoundsQuantityValue``
  BNodes (``qudt:lowerBound``/``upperBound``, in the parameter's storage
  unit and kind from ``model.param_map``) per ``model.bounds_props``, point-QuantityValue reference rate,
  informational ``dyn:hasSurfaceTstarRef``, the three derivation-span
  BNodes, ``dyn:hasCorridorProvenanceFlag`` markers,
  ``prov:wasGeneratedBy`` → the activity, and the creation stamps.
- ``<Folder>_derivation_activity.ttl`` — the
  :class:`dyn:BoundsDerivationActivity`: method ``dyn:UnboundedFit``,
  window settings on a ``dyn:CalibrationConfig`` BNode,
  ``dyn:hasProposalSigmaMultiplier``, the operator (``dyn:hasUser``),
  the creation stamps, ``prov:wasInformedBy`` per included test and
  analysis, ``prov:used`` per file read and for the card the derivation
  started from, each with a ``prov:qualifiedUsage`` carrying its checksum
  as read: the file's bytes, the card's values (the corridors carried
  over came from those values).
- ``<Folder>_derivation_card.json`` — the numeric record: fitted
  theta +/- sigma (Jacobian AND bootstrap), rms, replicate settings,
  full test manifest, proposed vs authored corridors.

Predecessor chaining: when ``predecessor_uri`` is given, the OLD card's
``dyn:supersededBy`` triple is the *caller's* responsibility (a legacy
graph card lives in ``user_data/individuals/``; a folder card's TTL can
be amended in place by :func:`mark_superseded`).

Ontology Terms
--------------
- ``dyn:BoundsDerivationActivity`` — the activity written per derivation
- ``dyn:UnboundedFit`` — the method individual recorded on that activity
- ``dyn:BoundsQuantityValue`` / ``qudt:lowerBound`` / ``qudt:upperBound``
  — the corridor BNodes emitted per entry in ``model.bounds_props`` and
  for the three derivation spans (``dyn:hasDerivationStrainRange`` /
  ``dyn:hasDerivationStrainRateRange`` / ``dyn:hasDerivationTstarRange``)
- ``qudt:unit`` / ``qudt:hasQuantityKind`` — on every corridor, the
  property's ``dyn:hasUnit`` and kind (``unit:UNITLESS`` on a
  dimensionless one), which the save gate's generated unit shapes require;
  cards written before 2026-12-25 carry none
- ``dyn:SpecifiedValue`` / ``dyn:DeterminedValue`` — value roles: the
  parameter corridors and the reference strain rate are specified (the
  box later calibrations search in), the derivation spans determined
- ``dyn:hasProposalSigmaMultiplier`` — the ``k`` in ``center +/- k*sigma``
- ``dyn:hasSurfaceTstarRef`` — informational reference ``T*`` on the card
- ``dyn:hasCorridorProvenanceFlag`` — per-corridor provenance markers
- ``dyn:supersededBy`` — predecessor chaining, amended by
  :func:`mark_superseded`
- ``prov:wasGeneratedBy`` — card → activity
- ``dyn:hasChecksum`` / ``dyn:SHA256_ValueDigest`` — the checksum of the
  card's values, stamped on the card
  (:func:`~dynamat.ontology.card_digest.stamp_card_digest`); a calibration
  run records it with its link to the card, and so does a later
  derivation that starts from the card
- ``prov:wasInformedBy`` / ``prov:used`` — activity → each included test
  and its analysis / each file read and the card it started from
  (:func:`~dynamat.ontology.run_inputs.write_run_inputs`)
- ``prov:qualifiedUsage`` / ``prov:Usage`` / ``prov:entity`` — the same
  link with the checksum as read: ``dyn:SHA256_Checksum`` of a file,
  ``dyn:SHA256_ValueDigest`` of the starting card's values
  (:func:`~dynamat.ontology.payload_checksum.write_used_values`, as a
  calibration run records its bounds card)
- ``dyn:hasUser`` — the operator, on the activity (required by
  ``dyn:ActivityShape``)
- ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` / ``dyn:hasAppVersion`` —
  on the card and the activity (required by ``dyn:ProvenanceStampRequiredShape``;
  the creator is a required argument)
- ``dyn:hasSoftware`` / ``dyn:hasAppCommit`` / ``dyn:hasUncommittedChanges`` —
  on the activity only: the code the derivation ran with
  (:func:`dynamat.ontology.provenance.add_code_stamps`)

Related Modules
---------------
- :mod:`.engine` — produces the fit result + corridors written here.
- :mod:`dynamat.ontology.query.bounds_card_index` — reads these folders.
- :mod:`dynamat.ontology.payload_checksum` — the usage of the starting
  card with the checksum of its values.

Public API
----------
- :func:`allocate_bounds_slot`
- :func:`write_bounds_derivation`
- :func:`mark_superseded`
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Optional

from rdflib import OWL, RDF, XSD, BNode, Graph, Literal, Namespace, URIRef

from dynamat.config import Config
from dynamat.models.constitutive import ConstitutiveModel
from dynamat.ontology.card_digest import stamp_card_digest
from dynamat.ontology.kept_analyses import keep_run_inputs
from dynamat.ontology.payload_checksum import write_used_values
from dynamat.ontology.run_inputs import write_run_inputs
from dynamat.ontology.provenance import add_code_stamps, running_code

if TYPE_CHECKING:
    from .engine import UnboundedFitResult

logger = logging.getLogger(__name__)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
PROV = Namespace("http://www.w3.org/ns/prov#")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
UNIT = Namespace("http://qudt.org/vocab/unit/")

#: Folder prefix per model family.
_PREFIX = {"johnson_cook": "JCBOUNDS", "zerilli_armstrong": "ZABOUNDS"}
#: Card local-name infix per model family.
_CARD_INFIX = {"johnson_cook": "JCBounds", "zerilli_armstrong": "ZABounds"}


def _bind(g: Graph) -> None:
    g.bind("dyn", DYN)
    g.bind("qudt", QUDT)
    g.bind("prov", PROV)
    g.bind("owl", OWL)
    g.bind("xsd", XSD)
    g.bind("qkdv", QKDV)
    g.bind("unit", UNIT)


def allocate_bounds_slot(
    bounds_root: Path, family: str, material_slug: str,
) -> tuple[str, int]:
    """Next free ``<PREFIX>BOUNDS_<MAT>_<NNN>`` folder name under the root.

    Scans existing folder names for the family's prefix and takes
    ``max(NNN) + 1`` — occupied slots are never reused, matching the
    run-finalize allocator's behaviour (an ensemble finalize allocates
    around occupied slots rather than renumbering).

    Parameters
    ----------
    bounds_root : pathlib.Path
        The material's ``bounds/`` directory. A missing directory yields
        slot 1.
    family : str
        Model family key selecting the folder prefix (e.g. ``"jc"``).
    material_slug : str
        Material slug embedded in the folder name.

    Returns
    -------
    tuple[str, int]
        ``(folder_name, nnn)``.
    """
    prefix = _PREFIX[family]
    pattern = re.compile(
        rf"^{re.escape(prefix)}_{re.escape(material_slug)}_(\d{{3}})$"
    )
    highest = 0
    if bounds_root.is_dir():
        for entry in bounds_root.iterdir():
            m = pattern.match(entry.name)
            if m:
                highest = max(highest, int(m.group(1)))
    nnn = highest + 1
    return f"{prefix}_{material_slug}_{nnn:03d}", nnn


#: Derivation span: dataset envelope key, property, quantity kind and unit
#: (the properties' ``qudt:hasQuantityKind`` / ``dyn:hasUnit``).
_DERIVATION_RANGES: tuple[tuple[str, str, str, str], ...] = (
    ("strain", "hasDerivationStrainRange", "qkdv:DimensionlessRatio", "unit:UNITLESS"),
    ("strain_rate", "hasDerivationStrainRateRange", "qkdv:StrainRate", "unit:PER-SEC"),
    ("tstar", "hasDerivationTstarRange", "qkdv:DimensionlessRatio", "unit:UNITLESS"),
)


def _corridor_bnode(
    g: Graph, lo: float, hi: float, role: URIRef, kind: str, unit: str,
) -> BNode:
    """Add a ``dyn:BoundsQuantityValue`` BNode carrying ``[lo, hi]`` to *g*.

    Typed *role*, stated in *unit* and *kind* (prefixed: ``"unit:MegaPA"``,
    ``"qkdv:ForcePerArea"``).
    """
    node = BNode()
    g.add((node, RDF.type, DYN.BoundsQuantityValue))
    g.add((node, RDF.type, role))
    g.add((node, QUDT.lowerBound, Literal(float(lo), datatype=XSD.double)))
    g.add((node, QUDT.upperBound, Literal(float(hi), datatype=XSD.double)))
    g.add((node, QUDT.unit, UNIT[unit.removeprefix("unit:")]))
    g.add((node, QUDT.hasQuantityKind, QKDV[kind.removeprefix("qkdv:")]))
    return node


def write_bounds_derivation(
    calibration_root: Path,
    material_slug: str,
    material_uri: str,
    model: ConstitutiveModel,
    result: "UnboundedFitResult",
    corridors: Mapping[str, tuple],
    *,
    bootstrap_sigma: Mapping[str, float] | None = None,
    n_bootstrap: int | None = None,
    bootstrap_seed: int | None = None,
    sigma_multiplier: float = 2.0,
    carried_over: Mapping[str, str] | None = None,
    edot_ref: float | None = None,
    surface_tstar_ref: float | None = None,
    derivation_ranges: Mapping[str, tuple] | None = None,
    window_settings: Mapping[str, object] | None = None,
    test_manifest: list | None = None,
    created_by_uri: str | None = None,
    predecessor_uri: str | None = None,
    predecessor_digest: str | None = None,
) -> Path:
    """Write one derivation folder; returns its path.

    A copy of each test file the derivation read is kept in its specimen's
    folder (:func:`~dynamat.ontology.kept_analyses.keep_run_inputs`).

    Parameters mirror what the export page assembles: the engine result,
    the operator-authored ``corridors`` (post-editing — the proposal is
    recorded in the JSON for audit), the dataset envelope
    (``derivation_ranges`` with ``"strain"`` / ``"strain_rate"`` /
    ``"tstar"`` keys), the loader window settings, and the manifest rows
    from :meth:`CalibrationDataset.manifest_records`.

    ``carried_over`` maps parameter name → source card URI string for
    corridors not derived from this dataset (emitted as
    ``dyn:hasCorridorProvenanceFlag "param=carried_over"``).

    Parameters
    ----------
    calibration_root : pathlib.Path
        The ``calibration/`` root; the folder lands under
        ``<root>/<material_slug>/bounds/``.
    material_slug : str
        Material slug used in the folder and card names.
    material_uri : str
        ``dyn:Material`` URI recorded as ``dyn:hasTargetMaterial``.
    model : ConstitutiveModel
        Registry descriptor supplying ``param_names`` and ``bounds_props``.
    result : UnboundedFitResult
        The free-fit result from :func:`~.engine.run_unbounded_fit`.
    corridors : Mapping[str, tuple]
        Operator-authored ``(lower, upper)`` per parameter, post-editing.
        The untouched proposal is recorded separately in the JSON.
    bootstrap_sigma : Mapping[str, float] or None, optional
        Per-parameter bootstrap sigma, recorded alongside the Jacobian one.
    n_bootstrap, bootstrap_seed : int or None, optional
        Replicate count and seed, recorded for reproducibility.
    sigma_multiplier : float, optional
        The ``k`` in ``center +/- k*sigma``. Defaults to 2.0.
    carried_over : Mapping[str, str] or None, optional
        Parameter name → source card URI for corridors not derived here.
    edot_ref : float or None, optional
        Reference strain rate written as a point QuantityValue.
    surface_tstar_ref : float or None, optional
        Informational reference ``T*`` written on the card.
    derivation_ranges : Mapping[str, tuple] or None, optional
        Dataset envelope keyed ``"strain"`` / ``"strain_rate"`` / ``"tstar"``.
    window_settings : Mapping[str, object] or None, optional
        Loader window settings recorded on the activity's config BNode.
    test_manifest : list or None, optional
        Manifest rows from ``CalibrationDataset.manifest_records``; each
        becomes a ``prov:wasInformedBy`` link, the file it was read from a
        ``prov:used`` one.
    created_by_uri : str
        ``dyn:User`` URI of the person deriving the bounds. Required
        despite the ``None`` default (kept for keyword compatibility):
        written as the activity's operator (``dyn:hasUser``) and as the
        creator (``dyn:hasCreatedBy``) of the activity and the card.
    predecessor_uri : str or None, optional
        Prior card this one supersedes (``prov:used`` on the activity).
        Amending the *old* card is the caller's responsibility — see
        :func:`mark_superseded`.
    predecessor_digest : str or None, optional
        The checksum of *predecessor_uri*'s values as the derivation read
        them (:func:`~dynamat.ontology.card_digest.card_value_digest` of
        the graph its carried-over corridors were read from), written as
        the ``prov:qualifiedUsage`` of the predecessor.  ``None`` writes
        the ``prov:used`` link alone; ignored without a predecessor.

    Returns
    -------
    pathlib.Path
        The created derivation folder.

    Raises
    ------
    ValueError
        If ``created_by_uri`` is empty (every derivation records who ran
        it; ruled 2026-09-30, review finding H8), or ``corridors`` does
        not cover every ``model.param_names`` entry, or an edge pair is
        inverted — a partial or inverted card would be rejected by the
        discovery layer's consumers anyway; failing at write time keeps
        the folder tree free of dead cards.
    FileExistsError
        If the allocated folder already exists (concurrent writers).
    """
    if not created_by_uri:
        raise ValueError(
            "write_bounds_derivation requires created_by_uri: the "
            "derivation activity and its bounds card record the dyn:User "
            "who created them (dyn:hasUser, dyn:hasCreatedBy). Pass that "
            "user's URI."
        )
    for name in model.param_names:
        if name not in corridors:
            raise ValueError(f"corridors missing parameter {name!r}")
        lo, hi = corridors[name]
        if not (float(lo) < float(hi)):
            raise ValueError(
                f"corridor for {name!r} is inverted or empty: ({lo}, {hi})"
            )

    bounds_root = Path(calibration_root) / material_slug / "bounds"
    folder_name, _ = allocate_bounds_slot(
        bounds_root, model.family, material_slug,
    )
    folder = bounds_root / folder_name
    folder.mkdir(parents=True, exist_ok=False)

    card_local = f"{material_slug}_{_CARD_INFIX[model.family]}_{folder_name.rsplit('_', 1)[-1]}"
    card_uri = DYN[card_local]
    activity_uri = DYN[f"{folder_name}_Derivation"]
    now = datetime.now()
    creator = URIRef(created_by_uri)
    created = Literal(now.isoformat(), datatype=XSD.dateTime)
    app_version = Literal(Config.VERSION, datatype=XSD.string)

    # ── Card TTL ────────────────────────────────────────────────────
    g = Graph()
    _bind(g)
    bounds_class = URIRef(str(DYN) + model.bounds_class.split(":", 1)[-1])
    g.add((card_uri, RDF.type, OWL.NamedIndividual))
    g.add((card_uri, RDF.type, bounds_class))
    g.add((card_uri, DYN.hasTargetMaterial, URIRef(material_uri)))
    for name, prop in model.bounds_props.items():
        pred = URIRef(str(DYN) + prop.split(":", 1)[-1])
        lo, hi = corridors[name]
        _local, kind, unit = model.param_map[name]
        # A search corridor specifies the box later calibrations search in.
        g.add((card_uri, pred, _corridor_bnode(g, lo, hi, DYN.SpecifiedValue, kind, unit)))
    if edot_ref is not None:
        qv = BNode()
        g.add((qv, RDF.type, QUDT.QuantityValue))
        g.add((qv, RDF.type, DYN.SpecifiedValue))
        g.add((qv, QUDT.hasQuantityKind, QKDV.StrainRate))
        g.add((qv, QUDT.numericValue,
               Literal(float(edot_ref), datatype=XSD.double)))
        g.add((qv, QUDT.unit, UNIT["PER-SEC"]))
        g.add((card_uri, DYN.hasReferenceStrainRate, qv))
    if surface_tstar_ref is not None:
        g.add((card_uri, DYN.hasSurfaceTstarRef,
               Literal(float(surface_tstar_ref), datatype=XSD.double)))
    for axis, prop, kind, unit in _DERIVATION_RANGES:
        rng = (derivation_ranges or {}).get(axis)
        if rng is not None:
            # The span of the data the corridors were derived from.
            g.add((card_uri, DYN[prop],
                   _corridor_bnode(g, rng[0], rng[1], DYN.DeterminedValue, kind, unit)))
    for name in sorted(carried_over or {}):
        g.add((card_uri, DYN.hasCorridorProvenanceFlag,
               Literal(f"{name}=carried_over")))
    g.add((card_uri, PROV.wasGeneratedBy, activity_uri))
    g.add((card_uri, DYN.hasCreatedBy, creator))
    g.add((card_uri, DYN.hasCreatedDate, created))
    g.add((card_uri, DYN.hasAppVersion, app_version))
    stamp_card_digest(g, card_uri)
    card_path = folder / f"{card_local}_bounds_card.ttl"
    g.serialize(destination=str(card_path), format="turtle")

    # ── Activity TTL ────────────────────────────────────────────────
    a = Graph()
    _bind(a)
    a.add((activity_uri, RDF.type, OWL.NamedIndividual))
    a.add((activity_uri, RDF.type, DYN.BoundsDerivationActivity))
    a.add((activity_uri, DYN.hasMethod, DYN.UnboundedFit))
    a.add((activity_uri, DYN.forMaterial, URIRef(material_uri)))
    a.add((activity_uri, DYN.hasProposalSigmaMultiplier,
           Literal(float(sigma_multiplier), datatype=XSD.double)))
    a.add((activity_uri, PROV.generated, card_uri))
    if predecessor_uri:
        a.add((activity_uri, PROV.used, URIRef(predecessor_uri)))
        if predecessor_digest:
            # The values the carried-over corridors came from.
            write_used_values(a, activity_uri, {predecessor_uri: predecessor_digest})
    a.add((activity_uri, DYN.hasUser, creator))
    a.add((activity_uri, DYN.hasCreatedBy, creator))
    a.add((activity_uri, DYN.hasCreatedDate, created))
    a.add((activity_uri, DYN.hasAppVersion, app_version))
    add_code_stamps(a, activity_uri, running_code())
    if window_settings:
        cfg = BNode()
        a.add((cfg, RDF.type, DYN.CalibrationConfig))
        _CFG_PROPS = {
            "stress_drop_fraction": (DYN.hasStressDropFraction, float, XSD.double),
            "min_stress_threshold": (DYN.hasMinStressThreshold, float, XSD.double),
            "min_strain_threshold": (DYN.hasMinStrainThreshold, float, XSD.double),
            "equilibrium_gated_start": (DYN.hasEquilibriumGatedStart, bool, XSD.boolean),
        }
        for key, (pred, cast, datatype) in _CFG_PROPS.items():
            val = window_settings.get(key)
            if val is not None:
                a.add((cfg, pred, Literal(cast(val), datatype=datatype)))
        # Batch filter: ``batch_uris`` (list, the GUI's resolved filter)
        # and legacy singular ``batch_uri`` both emit one
        # dyn:hasSpecimenBatchFilter triple per batch.
        batches = list(window_settings.get("batch_uris") or [])
        single = window_settings.get("batch_uri")
        if single:
            batches.append(single)
        for batch in batches:
            a.add((cfg, DYN.hasSpecimenBatchFilter, URIRef(batch)))
        a.add((activity_uri, DYN.hasCalibrationConfig, cfg))
    used = [row for row in (test_manifest or []) if row.get("included")]
    write_run_inputs(
        a, activity_uri,
        tests=[row["test_uri"] for row in used],
        files={row["file_uri"]: row["file_checksum"] for row in used if row.get("file_checksum")},
        analyses=[row.get("analysis_uri", "") for row in used],
    )
    activity_path = folder / f"{folder_name}_derivation_activity.ttl"
    a.serialize(destination=str(activity_path), format="turtle")

    # ── JSON numeric record ─────────────────────────────────────────
    record = {
        "card_uri": str(card_uri),
        "activity_uri": str(activity_uri),
        "material_uri": material_uri,
        "model_key": result.model_key,
        "method": "UnboundedFit",
        "fitted_params": result.params,
        "sigma_jacobian": result.sigma,
        "sigma_bootstrap": dict(bootstrap_sigma) if bootstrap_sigma else None,
        "n_bootstrap": n_bootstrap,
        "bootstrap_seed": bootstrap_seed,
        "rms_residual": result.rms_residual,
        "n_tests": result.n_tests,
        "n_effective": result.n_effective,
        "fixed_params": result.fixed_params,
        "sigma_multiplier": sigma_multiplier,
        "corridors": {k: list(v) for k, v in corridors.items()},
        "carried_over": dict(carried_over or {}),
        "edot_ref": edot_ref,
        "surface_tstar_ref": surface_tstar_ref,
        # None-valued axes (no dataset evidence for that axis) are
        # omitted, matching the TTL section's skip above.
        "derivation_ranges": {
            k: list(v) for k, v in (derivation_ranges or {}).items()
            if v is not None
        },
        "window_settings": {
            k: v for k, v in (window_settings or {}).items()
        },
        "test_manifest": test_manifest or [],
        "predecessor_uri": predecessor_uri,
        "timestamp": now.isoformat(),
        "generator": "Bounds Derivation (DynaMat GUI)",
    }
    json_path = folder / f"{folder_name}_derivation_card.json"
    json_path.write_text(
        json.dumps(record, indent=2), encoding="utf-8",
    )

    keep_run_inputs(folder)
    logger.info("Bounds derivation written: %s (card %s)", folder, card_uri)
    return folder


def mark_superseded(card_folder: Path, successor_uri: str) -> None:
    """Amend a folder card in place with ``dyn:supersededBy``.

    The one sanctioned mutation of a card after writing — it changes
    the card's *offer* status, not its meaning.  Legacy graph cards
    (``user_data/individuals/``) are the caller's problem; this only
    handles folder cards.

    Parameters
    ----------
    card_folder : pathlib.Path
        Derivation folder holding exactly one ``*_bounds_card.ttl``.
    successor_uri : str
        URI of the card that supersedes this one. Any existing
        ``dyn:supersededBy`` triple is replaced, not appended.

    Raises
    ------
    FileNotFoundError
        If the folder holds no ``*_bounds_card.ttl``.
    """
    ttls = sorted(Path(card_folder).glob("*_bounds_card.ttl"))
    if not ttls:
        raise FileNotFoundError(f"No bounds-card TTL in {card_folder}")
    g = Graph()
    g.parse(ttls[0], format="turtle")
    _bind(g)
    card = next(g.subjects(DYN.hasTargetMaterial, None))
    g.remove((card, DYN.supersededBy, None))
    g.add((card, DYN.supersededBy, URIRef(successor_uri)))
    g.serialize(destination=str(ttls[0]), format="turtle")
    logger.info("%s superseded by %s", card, successor_uri)
