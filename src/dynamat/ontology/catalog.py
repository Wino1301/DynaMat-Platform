"""
Catalog individuals: identity, placement and save-time checks, without Qt.

Role
----
The rules the catalog editor (``IndividualManagerWidget``) applies when
it saves a reusable individual (a material, a bar, a strain gauge, a
user, ...), lifted out of the widget so the headless catalog service
(:mod:`dynamat.services.catalog`) applies the same ones:

- **Identity**: :func:`generate_individual_uri` composes the canonical
  URI from the class's identity fields (User: first + last name;
  Material: ``dyn:hasMaterialCode``; PhaseDescription, PulseShaperDisc
  and the three bars: composed from material codes and dimensions;
  PulseShaperStack: composed from its two layers' URIs;
  JCParameterBounds / ZAParameterBounds: the target material's local
  name), then falls back
  to the ``rdfs:label``, ``dyn:hasName``, the first string field and a
  timestamp.
- **Placement**: :func:`individual_output_path` routes the entry to the
  open or the restricted (export-controlled, never synced) individuals
  file; :func:`locate_individual_file` finds the file that holds a
  stored entry, so an edit that flips the flag moves it.
- **Class**: :func:`concrete_subclasses` lists the subclasses a
  ``rdf:type`` may name (Material -> AluminiumAlloy, ...; Bar ->
  IncidentBar, ...).
- **Guards**: :func:`conflicting_bounds_card` (one target-material
  bounds card per material), :func:`strip_unfilled_provenanced` and
  :func:`missing_source_fields` (a catalog measurement the user filled
  must name its source).
- **Metadata**: :func:`rdf_metadata_triples` (the ``rdfs:label`` /
  ``rdfs:comment`` band) and :func:`stamp_entity_metadata` (creation /
  modification stamps, with the ``dyn:User`` / ``dyn:Laboratory``
  bootstrap exception).

Ontology Terms
--------------
- ``gui:allowsUserCreation`` -- marks the classes the editor authors
- ``dyn:hasMaterialCode`` -- URI segment of materials, shapers, bars, phases
- ``dyn:hasFirstName`` / ``dyn:hasLastName`` -- the User URI
- ``dyn:hasMaterial`` / ``dyn:hasOriginalDiameter`` / ``dyn:hasThickness``
  / ``dyn:hasOriginalLength`` -- the PulseShaperDisc and Bar URIs
- ``dyn:hasStrikerSideLayer`` / ``dyn:hasBarSideLayer`` -- the
  PulseShaperStack URI
- ``dyn:PulseShaperDisc`` / ``dyn:PulseShaperStack`` -- filed together in
  ``pulse_shaper_individuals.ttl`` (:data:`SHARED_FILE_CLASSES`)
- ``dyn:hasPhase1Material`` / ``dyn:hasPhase2Material`` /
  ``dyn:hasPhase1VolumeFraction`` / ``dyn:hasPhase2VolumeFraction`` --
  the PhaseDescription URI
- ``dyn:hasTargetMaterial`` / ``dyn:hasMaterialClass`` -- the bounds-card
  URI and the one-card-per-material guard
- ``dyn:JCParameterBounds`` / ``dyn:ZAParameterBounds`` -- the bounds cards
- ``dyn:IncidentBar`` / ``dyn:StrikerBar`` /
  ``dyn:TransmissionBar`` -- class-specific URI branches
- ``dyn:isExportControlled`` -- routes the entry to the restricted tree
- ``dyn:hasName`` -- legacy URI input
- ``rdfs:label`` / ``rdfs:comment`` -- the metadata band
- ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` -- creation stamps

Related Modules
---------------
- :mod:`dynamat.gui.widgets.forms.individual_manager` -- the editor;
  its methods delegate here
- :mod:`dynamat.services.catalog` -- the headless save
- :mod:`dynamat.ontology.consensus.consensus_runner` -- writes a
  consensus value into the file :func:`locate_individual_file` finds,
  else :func:`individual_output_path`
- :mod:`dynamat.ontology.query.export_control` -- the controlled-material
  lookup
- :mod:`dynamat.ontology.provenance` -- the stamps
- :mod:`dynamat.gui.parsers.individual_writer` -- the writer

Notes
-----
**Why here.**  Every function is a pure ontology / config query, so it
sits in the ontology layer next to :mod:`dynamat.ontology.provenance`
(the stamps the editor and the specimen service already share), below
both of its callers: the GUI and the services import downward, and
nothing here imports ``dynamat.gui``.

**Form-data keys.**  The editor's form data is keyed by full property
URIs; programmatic callers and tests also pass ``dyn:`` CURIEs.  Every
lookup here reads both spellings, as the editor always did.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS

from dynamat.config import config
from dynamat.ontology.core.namespace_manager import NamespaceManager
from dynamat.ontology.provenance import apply_provenance_stamps

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

DYN = "https://dynamat.utep.edu/ontology#"
_ALLOWS_USER_CREATION = "https://dynamat.utep.edu/ontology/gui#allowsUserCreation"
_MM ="http://qudt.org/vocab/unit/MilliM"
_MM_PER_INCH = 25.4

#: Class names whose individuals omit the class prefix in the generated
#: URI: materials are ``dyn:Al6061_T6`` (not ``dyn:Material_Al6061_T6``),
#: against the strain-gauge convention ``dyn:StrainGauge_SHPB_001``.
NO_CLASS_PREFIX_CLASSES = frozenset({
    "Material", "SpecimenBatchID", "JCParameterBounds", "ZAParameterBounds",
})

#: Class name -> the prefix its label-driven URIs use instead of its own
#: name: a disc keeps the ``dyn:PulseShaper_`` prefix its composed URI
#: (and every disc stored before the disc / stack split) carries.
CLASS_URI_PREFIXES = {"PulseShaperDisc": "PulseShaper"}

#: Bounds-card class -> URI suffix: ``dyn:SS316_JCBounds`` (target
#: material) or ``dyn:MetalJCBounds`` (material class only).
BOUNDS_CARD_SUFFIXES = {"JCParameterBounds": "JCBounds", "ZAParameterBounds": "ZABounds"}

#: Classes that may be saved without an active user: on a fresh install
#: the first User, and the Laboratory they belong to, are authored before
#: any User exists to attribute them to.  Every other class needs one.
USER_INDEPENDENT_CLASSES = frozenset({"User", "Laboratory"})

#: Source categories a catalog measurement may name (the provenanced
#: widget's combo).  ``"Computed"`` marks a rule-derived value and
#: :data:`CONSENSUS_SOURCE` an aggregate; neither is the user's to pick.
SOURCE_CATEGORIES = ("Literature", "User", "Experimental")

#: Source of a value ``ConsensusRunner`` aggregated from tests; read-only.
CONSENSUS_SOURCE = "Consensus"

#: Catalog class -> the class whose individuals file it shares.  The two
#: pulse-shaper forms (a disc, a stack of discs) file into one
#: ``pulse_shaper_individuals.ttl``, the file the shapers lived in before
#: the split, so a lab's shapers stay in one place.
SHARED_FILE_CLASSES = {"PulseShaperDisc": "PulseShaper", "PulseShaperStack": "PulseShaper"}

#: Local-name prefix of a disc URI, dropped from the layers' names in a
#: stack URI (``PulseShaperStack_CU101_3mm_381um__ST4140_6mm_3175um``).
_DISC_URI_PREFIX = "PulseShaper_"

#: The concrete bar classes; a ``dyn:Bar`` URI names one of them.
BAR_CLASSES = ("IncidentBar", "StrikerBar", "TransmissionBar")

#: Bars at least this long (in whole inches) and a multiple of 12 are
#: named in feet (``8ft``); shorter ones in inches (``18in``).
_FEET_THRESHOLD_IN = 24

#: Characters the label-driven URI strategy keeps (everything else -> ``_``).
_URI_UNSAFE = re.compile(r"[^A-Za-z0-9_]")


# ============================================================================
# Small helpers
# ============================================================================

def own_values(value: Any) -> list[Any]:
    """
    A catalog field's values without the ``"Consensus"`` ones.

    A field may hold the entry's own value beside the one
    ``ConsensusRunner`` aggregated from the tests (a steel's wave speed).
    The user edits the former; the latter is read-only.

    Parameters
    ----------
    value : Any
        One value or a list of them, measurements as dicts.

    Returns
    -------
    list of Any
        Empty for ``None`` and for a field that holds only Consensus
        values.
    """
    return [v for v in (value if isinstance(value, list) else [value])
            if v is not None
            and not (isinstance(v, Mapping) and v.get("source") == CONSENSUS_SOURCE)]


def class_local_name(class_uri: str) -> str:
    """Local name of a class URI (``#`` fragment, ``prefix:`` form or bare name)."""
    if "#" in class_uri:
        return class_uri.split("#")[-1]
    if ":" in class_uri:
        return class_uri.split(":")[-1]
    return class_uri


def _field(form_data: Mapping[str, Any], local: str) -> Any:
    """A form-data value under its ``dyn:`` CURIE, else under its full URI."""
    return form_data.get(f"dyn:{local}", form_data.get(f"{DYN}{local}"))


def _uri_local_name(uri: str) -> str:
    """The local name of a full URI or a ``dyn:`` CURIE (form data carries both)."""
    return NamespaceManager.extract_local_name(str(uri))


def qv_value_in_unit(
    om: OntologyManager, entry: Any, to_unit_uri: str,
) -> float | None:
    """
    Numeric value of a measurement dict converted to *to_unit_uri*.

    The URI generators compose dimension segments (``3mm``, ``0375in``)
    from form data whose ``value`` is in whatever unit the form showed,
    so the value is converted first: a diameter typed as ``0.375`` inch
    must not be read as ``0.375`` mm.

    Parameters
    ----------
    om : OntologyManager
        Supplies the QUDT unit manager.
    entry : Any
        A measurement dict (``{"value", "unit", ...}``) or a bare number
        (returned as is: no unit to convert from).
    to_unit_uri : str
        Full target unit URI.

    Returns
    -------
    float or None
        The converted value; ``None`` when *entry* is missing or not
        numeric.  A failed conversion logs a warning and returns the raw
        value, as the editor always did.
    """
    if isinstance(entry, dict):
        raw = entry.get("value")
        if raw is None:
            return None
        try:
            raw = float(raw)
        except (TypeError, ValueError):
            return None
        source_unit = entry.get("unit", "")
        if not source_unit or source_unit == to_unit_uri:
            return raw
        try:
            from dynamat.ontology.qudt import QUDTConverter

            return QUDTConverter(om.qudt_manager).convert(raw, source_unit, to_unit_uri)
        except Exception:  # unknown unit or kind mismatch: keep the raw number
            logger.warning(
                "Unit conversion failed for URI generator: %s %s -> %s; "
                "falling back to raw value", raw, source_unit, to_unit_uri,
            )
            return raw
    try:
        return float(entry) if entry is not None else None
    except (TypeError, ValueError):
        return None


def material_code_for_uri(om: OntologyManager, material_uri: str) -> str | None:
    """
    ``dyn:hasMaterialCode`` of a material, else its URI local name.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology (the material individuals).
    material_uri : str
        Full URI of the material.

    Returns
    -------
    str or None
        The code; the local name when the material has none (so a
        partially annotated individual still yields a usable URI);
        ``None`` for an empty input.
    """
    if not material_uri or om is None:
        return None
    try:
        code = om.graph.value(URIRef(material_uri), URIRef(f"{DYN}hasMaterialCode"))
        if code is not None:
            return str(code)
        if "#" in material_uri:
            return material_uri.split("#")[-1]
        return material_uri.split("/")[-1] or None
    except Exception as exc:  # malformed URI text: no code, the caller falls through
        logger.warning("Failed to resolve hasMaterialCode for %s: %s", material_uri, exc)
        return None


# ============================================================================
# URI generation
# ============================================================================

def generate_individual_uri(
    om: OntologyManager, class_uri: str, form_data: Mapping[str, Any], *,
    actual_class_uri: str | None = None, label: str | None = None,
    now: datetime | None = None,
) -> str:
    """
    The URI a new individual of *class_uri* is saved under.

    Strategy chain, first match wins:

    2. **Class-specific identity**, tried first because the composed URI
       is the canonical identity other records reference:
       User ``dyn:User_{First}{Last}``; Material ``dyn:{code}``;
       PulseShaperDisc ``dyn:PulseShaper_{code}_{d}mm_{t}um``;
       PulseShaperStack ``dyn:PulseShaperStack_{striker}__{bar}`` (each
       layer's local name without ``PulseShaper_``, striker side first);
       IncidentBar / StrikerBar / TransmissionBar
       ``dyn:{Class}_{code}_{length}_{diameter}`` (length in ft when a
       whole number of feet of at least 2 ft, else in; diameter as
       4-digit thousandths of an inch); PhaseDescription
       ``dyn:PhaseDescription_{code1}_{pct1}_{code2}_{pct2}``;
       JCParameterBounds ``dyn:{TargetLocalName}_JCBounds`` or, with
       only a material class, ``dyn:{ClassLocalName}JCBounds``
       (ZAParameterBounds: ``_ZABounds`` / ``ZABounds``).  A
       branch whose fields are incomplete falls through.
    0. *label* (the editor's ``rdfs:label`` band), sanitised to
       alphanumerics and underscores.
    1. ``dyn:hasName`` (legacy).
    3. ``rdfs:label`` in *form_data* (legacy programmatic callers).
    4. The first non-empty string field, clipped to 20 characters.
    5. A timestamp.

    Classes in :data:`NO_CLASS_PREFIX_CLASSES` drop the ``{Class}_``
    prefix in strategies 0-5; :data:`CLASS_URI_PREFIXES` renames it
    (a disc: ``PulseShaper_``).

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology (material codes, unit conversion).
    class_uri : str
        The class the form shows (``dyn:Bar`` for every bar).
    form_data : mapping of str to Any
        Field values, keyed by full URIs or ``dyn:`` CURIEs; measurement
        values are dicts in any compatible unit.
    actual_class_uri : str or None, optional
        The ``rdf:type`` being written (the editor's Class Type
        selection).  Names the bar class when *class_uri* is ``dyn:Bar``;
        without one a ``dyn:Bar`` falls through to the label strategies.
    label : str or None, optional
        The ``rdfs:label`` text (strategy 0).
    now : datetime or None, optional
        Clock for the timestamp fallback (tests).

    Returns
    -------
    str
        A ``dyn:`` CURIE.
    """
    class_name = class_local_name(class_uri)
    prefix = ("" if class_name in NO_CLASS_PREFIX_CLASSES
              else f"{CLASS_URI_PREFIXES.get(class_name, class_name)}_")

    composed = _class_specific_uri(om, class_name, form_data, actual_class_uri)
    if composed is not None:
        return composed

    # Strategy 0: the rdfs:label band.
    if label and label.strip():
        raw = label.strip()
        sanitised = _URI_UNSAFE.sub("_", raw.replace(" ", "_").replace("-", "_"))
        sanitised = re.sub(r"_+", "_", sanitised).strip("_")
        if sanitised:
            return f"dyn:{prefix}{sanitised}"

    # Strategy 1: dyn:hasName (legacy).
    for key in ("dyn:hasName", f"{DYN}hasName"):
        if key in form_data and form_data[key]:
            name = str(form_data[key]).replace(" ", "_").replace("-", "_")
            return f"dyn:{prefix}{name}"

    # Strategy 3: rdfs:label in the form data (legacy).
    for key in ("rdfs:label", str(RDFS.label)):
        if key in form_data and form_data[key]:
            text = str(form_data[key]).replace(" ", "_").replace("-", "_")
            return f"dyn:{prefix}{text}"

    # Strategy 4: the first non-empty string field.
    for value in form_data.values():
        if value and isinstance(value, str) and value.strip():
            clean = value.strip()[:20].replace(" ", "_").replace("-", "_")
            return f"dyn:{prefix}{clean}"

    # Strategy 5: a timestamp.
    return f"dyn:{prefix}{(now or datetime.now()).strftime('%Y%m%d_%H%M%S')}"


def _class_specific_uri(
    om: OntologyManager, class_name: str, form_data: Mapping[str, Any],
    actual_class_uri: str | None,
) -> str | None:
    """Strategy 2: the URI composed from the class's identity fields, or ``None``."""
    if class_name == "User":
        first = _field(form_data, "hasFirstName") or ""
        last = _field(form_data, "hasLastName") or ""
        if first and last:
            return f"dyn:User_{first}{last}".replace(" ", "")
        return None

    if class_name == "Material":
        for key in ("dyn:hasMaterialCode", f"{DYN}hasMaterialCode"):
            if key in form_data and form_data[key]:
                return f"dyn:{str(form_data[key]).replace(' ', '_')}"
        return None

    if class_name == "PulseShaperStack":
        striker = _field(form_data, "hasStrikerSideLayer")
        bar = _field(form_data, "hasBarSideLayer")
        if striker and bar:
            layers = [_uri_local_name(str(layer)) for layer in (striker, bar)]
            if all(layers):
                parts = [name.removeprefix(_DISC_URI_PREFIX) for name in layers]
                return f"dyn:PulseShaperStack_{parts[0]}__{parts[1]}"
        return None

    if class_name == "PulseShaperDisc":
        material = _field(form_data, "hasMaterial")
        diameter = qv_value_in_unit(om, _field(form_data, "hasOriginalDiameter"), _MM)
        thickness = qv_value_in_unit(om, _field(form_data, "hasThickness"), _MM)
        if material and diameter is not None and thickness is not None:
            code = material_code_for_uri(om, str(material))
            if code:
                try:
                    diameter_mm = int(round(diameter))
                    thickness_um = int(round(thickness * 1000))
                except (TypeError, ValueError):
                    return None
                return f"dyn:PulseShaper_{code}_{diameter_mm}mm_{thickness_um}um"
        return None

    if class_name == "Bar" or class_name in BAR_CLASSES:
        return _bar_uri(om, class_name, form_data, actual_class_uri)

    if class_name == "PhaseDescription":
        p1_material = _field(form_data, "hasPhase1Material")
        p2_material = _field(form_data, "hasPhase2Material")
        p1_fraction = _field(form_data, "hasPhase1VolumeFraction")
        p2_fraction = _field(form_data, "hasPhase2VolumeFraction")
        if p1_material and p2_material and p1_fraction is not None and p2_fraction is not None:
            p1_code = material_code_for_uri(om, str(p1_material))
            p2_code = material_code_for_uri(om, str(p2_material))
            if p1_code and p2_code:
                try:
                    p1_pct = int(round(float(p1_fraction) * 100))
                    p2_pct = int(round(float(p2_fraction) * 100))
                except (TypeError, ValueError):
                    return None
                return f"dyn:PhaseDescription_{p1_code}_{p1_pct}_{p2_code}_{p2_pct}"
        return None

    if class_name in BOUNDS_CARD_SUFFIXES:
        # Keyed on the material's URI local name, not its code: Al6061_T6's
        # code is AL6061T6 but its card is dyn:Al6061_T6_JCBounds.
        suffix = BOUNDS_CARD_SUFFIXES[class_name]
        target = _field(form_data, "hasTargetMaterial")
        material_class = _field(form_data, "hasMaterialClass")
        if target and _uri_local_name(target):
            return f"dyn:{_uri_local_name(target)}_{suffix}"
        if material_class and _uri_local_name(material_class):
            return f"dyn:{_uri_local_name(material_class)}{suffix}"
        return None

    return None


def _bar_uri(
    om: OntologyManager, class_name: str, form_data: Mapping[str, Any],
    actual_class_uri: str | None,
) -> str | None:
    """``dyn:{BarClass}_{code}_{length}_{diameter}`` (the lab's bar-stock naming)."""
    if class_name == "Bar":
        resolved = class_local_name(actual_class_uri) if actual_class_uri else None
        uri_class = resolved if resolved in BAR_CLASSES else None
    else:
        uri_class = class_name

    material = _field(form_data, "hasMaterial")
    diameter = qv_value_in_unit(om, _field(form_data, "hasOriginalDiameter"), _MM)
    length = qv_value_in_unit(om, _field(form_data, "hasOriginalLength"), _MM)
    if not (uri_class and material and diameter is not None and length is not None):
        return None
    code = material_code_for_uri(om, str(material))
    if not code:
        return None
    try:
        length_seg = _length_to_imperial(length)
        diameter_seg = _diameter_to_imperial(diameter)
    except (TypeError, ValueError):
        return None
    return f"dyn:{uri_class}_{code}_{length_seg}_{diameter_seg}"


def _length_to_imperial(mm: float) -> str:
    """304.8 -> ``12in``, 457.2 -> ``18in``, 1828.8 -> ``6ft``, 2438.4 -> ``8ft``."""
    inches = int(round(mm / _MM_PER_INCH))
    if inches >= _FEET_THRESHOLD_IN and inches % 12 == 0:
        return f"{inches // 12}ft"
    return f"{inches}in"


def _diameter_to_imperial(mm: float) -> str:
    """Thousandths of an inch, 4-digit zero-padded: 9.525 -> ``0375in``."""
    return f"{int(round(mm / _MM_PER_INCH * 1000)):04d}in"


# ============================================================================
# Class
# ============================================================================

def user_creatable_classes(om: OntologyManager) -> list[str]:
    """
    The catalog classes the editor authors (``gui:allowsUserCreation true``).

    Returns
    -------
    list of str
        Full class URIs, sorted.
    """
    flag = URIRef(_ALLOWS_USER_CREATION)
    return sorted(
        str(cls) for cls, value in om.graph.subject_objects(flag)
        if isinstance(cls, URIRef) and isinstance(value, Literal) and value.toPython() is True
    )


def catalog_form_class(om: OntologyManager, class_uri: str) -> str | None:
    """
    The user-creatable class whose form an individual of *class_uri* uses.

    *class_uri* itself when it is user-creatable (``dyn:Material``,
    ``dyn:StrainGauge``), else its nearest user-creatable ancestor along
    ``rdfs:subClassOf`` (``dyn:SteelAlloy`` -> ``dyn:Material``,
    ``dyn:IncidentBar`` -> ``dyn:Bar``).

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology.
    class_uri : str
        Prefixed or full class URI.

    Returns
    -------
    str or None
        Full URI of the form class; ``None`` when no class on the chain
        is user-creatable.
    """
    creatable = set(user_creatable_classes(om))
    start = URIRef(str(om.namespace_manager.resolve_prefixed_uri(class_uri)))
    frontier, seen = [start], {start}
    while frontier:
        for cls in frontier:
            if str(cls) in creatable:
                return str(cls)
        parents = [p for cls in frontier for p in om.graph.objects(cls, RDFS.subClassOf)
                   if isinstance(p, URIRef) and p not in seen]
        seen.update(parents)
        frontier = parents
    return None


def concrete_subclasses(om: OntologyManager, class_uri: str) -> list[tuple[str, str]]:
    """
    The subclasses an individual of *class_uri* may be typed as.

    Walks ``rdfs:subClassOf`` transitively below *class_uri* (the class
    itself excluded: a Material entry is typed AluminiumAlloy, SteelAlloy,
    ...), sorted by label.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology.
    class_uri : str
        Prefixed or full class URI.

    Returns
    -------
    list of (str, str)
        ``(label, uri)``, the URI as a ``dyn:`` CURIE when in the
        platform namespace; empty when the class has no subclasses.
    """
    ns = om.namespace_manager
    full = ns.resolve_prefixed_uri(class_uri)
    if full is None:
        return []
    graph = om.graph
    seen: set[URIRef] = set()
    stack = [URIRef(str(full))]
    while stack:
        current = stack.pop()
        for sub in graph.subjects(RDFS.subClassOf, current):
            if isinstance(sub, URIRef) and sub not in seen:
                seen.add(sub)
                stack.append(sub)
    dyn_ns = str(ns.DYN)
    items: list[tuple[str, str]] = []
    for sub in seen:
        labels = list(graph.objects(sub, RDFS.label))
        display = str(labels[0]) if labels else str(sub).split("#")[-1]
        text = str(sub)
        items.append((display, f"dyn:{text[len(dyn_ns):]}" if text.startswith(dyn_ns) else text))
    items.sort(key=lambda item: item[0].lower())
    return items


# ============================================================================
# Guards
# ============================================================================

def conflicting_bounds_card(
    om: OntologyManager, class_uri: str, form_data: Mapping[str, Any],
    current_uri: str | None,
) -> str | None:
    """
    Another bounds card of the same model that targets the same material.

    One target-material corridor per material and model: a second
    JCParameterBounds card for the same ``dyn:hasTargetMaterial`` would
    shadow the first and, the URI being derived from the target, silently
    overwrite it.  Only cards of the class being saved count: the JC and
    the ZA corridor of one material (``dyn:SS316_JCBounds``,
    ``dyn:SS316_ZABounds``) share the predicate but not the model.  The
    class fallback (``dyn:MetalJCBounds``, no target) is never flagged.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology (the stored cards).
    class_uri : str
        The class being saved; any class but ``JCParameterBounds`` /
        ``ZAParameterBounds`` -> ``None``.
    form_data : mapping of str to Any
        Field values; ``dyn:hasTargetMaterial`` is read.
    current_uri : str or None
        The card being edited (excluded); ``None`` for a new card.

    Returns
    -------
    str or None
        Full URI of the conflicting card, or ``None``.
    """
    if class_local_name(class_uri or "") not in BOUNDS_CARD_SUFFIXES:
        return None
    target = form_data.get("dyn:hasTargetMaterial", form_data.get(f"{DYN}hasTargetMaterial"))
    if not target:
        return None
    ns = om.namespace_manager
    target_ref = ns.resolve_prefixed_uri(str(target))
    self_ref = ns.resolve_prefixed_uri(str(current_uri)) if current_uri else None
    card_class = URIRef(DYN + class_local_name(class_uri))
    for subject in om.graph.subjects(URIRef(f"{DYN}hasTargetMaterial"), target_ref):
        if subject != self_ref and (subject, RDF.type, card_class) in om.graph:
            return str(subject)
    return None


def strip_unfilled_provenanced(
    data: Mapping[str, Any], provenanced: Iterable[str],
) -> dict[str, Any]:
    """
    Drop provenanced measurements the user did not fill.

    A provenanced (``gui:requiresProvenance``) measurement whose value is
    ``0.0`` and that names no ``source`` carries nothing the user meant
    to record; persisting it would claim, say, a zero wave speed.  Other
    entries pass through.

    Parameters
    ----------
    data : mapping of str to Any
        Form data.
    provenanced : iterable of str
        The provenanced property URIs on the form.

    Returns
    -------
    dict of str to Any
        The kept entries.
    """
    provenanced = set(provenanced)
    return {
        key: value for key, value in data.items()
        if not (key in provenanced and isinstance(value, dict)
                and value.get("value") == 0.0 and "source" not in value)
    }


def missing_source_fields(
    data: Mapping[str, Any], provenanced: Iterable[str],
) -> list[str]:
    """
    Local names of the provenanced measurements in *data* without a ``source``.

    Run on the post-strip data (:func:`strip_unfilled_provenanced`), so
    the check and the writer agree on which values are written: every
    one of those needs a ``dc:source``.

    Parameters
    ----------
    data : mapping of str to Any
        Form data after the strip.
    provenanced : iterable of str
        The provenanced property URIs on the form (in form order).

    Returns
    -------
    list of str
        Property local names; empty when the data may be saved.
    """
    missing: list[str] = []
    for prop in provenanced:
        entry = data.get(prop)
        if entry is None or (isinstance(entry, dict) and entry.get("source")):
            continue
        missing.append(prop.split("#")[-1])
    return missing


# ============================================================================
# Placement
# ============================================================================

def individuals_filename(class_uri: str) -> str:
    """
    ``dyn:StrainGauge`` -> ``strain_gauge_individuals.ttl`` (acronym runs kept).

    A class in :data:`SHARED_FILE_CLASSES` takes its partner's file:
    ``dyn:PulseShaperDisc`` and ``dyn:PulseShaperStack`` ->
    ``pulse_shaper_individuals.ttl``.
    """
    name = class_local_name(class_uri)
    name = SHARED_FILE_CLASSES.get(name, name)
    # Two passes so acronym runs survive: DAQChannelConfig -> daq_channel_config.
    step = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", step).lower()
    return f"{snake}_individuals.ttl"


def form_export_flag(form_data: Mapping[str, Any]) -> bool:
    """The ``dyn:isExportControlled`` value in *form_data* (bool, or a loaded string)."""
    for key in ("dyn:isExportControlled", f"{DYN}isExportControlled"):
        value = form_data.get(key)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() == "true"
    return False


def references_controlled_material(om: OntologyManager, form_data: Mapping[str, Any]) -> bool:
    """
    ``True`` when any URI-valued field names an export-controlled material.

    A batch or a phase description that links a controlled material must
    itself live in the restricted file.  Predicate-agnostic: every
    URI-shaped value (scalar or list item) is checked.
    """
    from dynamat.ontology.core.namespace_manager import NamespaceManager
    from dynamat.ontology.query.export_control import is_material_export_controlled

    candidates = [
        item for value in form_data.values()
        for item in (value if isinstance(value, list) else [value])
        if isinstance(item, str) and (NamespaceManager.looks_like_uri(item)
                                      or item.startswith("dyn:"))
    ]
    return any(is_material_export_controlled(om, uri) for uri in candidates)


def individual_output_path(
    om: OntologyManager, class_uri: str, form_data: Mapping[str, Any] | None = None,
) -> Path:
    """
    The individuals file an entry of *class_uri* is written to.

    ``Config.RESTRICTED_INDIVIDUALS_DIR`` (local-only, never synced) when
    *form_data* carries a truthy ``dyn:isExportControlled`` or links a
    controlled material; ``Config.USER_INDIVIDUALS_DIR`` otherwise.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology (the material flags).
    class_uri : str
        The form's class (``dyn:Bar``, not the bar subclass).
    form_data : mapping of str to Any or None, optional
        Field values; ``None`` -> the open tree.

    Returns
    -------
    pathlib.Path
        ``<root>/<class>_individuals.ttl``.
    """
    from dynamat.ontology.query.export_control import individuals_dir_for_flag

    controlled = form_data is not None and (
        form_export_flag(form_data) or references_controlled_material(om, form_data))
    return individuals_dir_for_flag(controlled) / individuals_filename(class_uri)


def locate_individual_file(
    om: OntologyManager, class_uri: str, individual_uri: str, *, any_file: bool = False,
) -> Path | None:
    """
    The individuals file that holds *individual_uri*, open root first.

    The stored entry follows the export-control flag of its last save,
    which the current form need not show, so an edit reads its location
    here.

    Parameters
    ----------
    om : OntologyManager
        Supplies URI resolution.
    class_uri : str
        The form's class (names the file searched first).
    individual_uri : str
        Prefixed or full URI.
    any_file : bool, optional
        ``False`` (the editor's delete): only the class's file in each
        root.  ``True`` (the catalog service, ``ConsensusRunner``): then
        every other ``*.ttl`` in the two roots, for an entry filed
        elsewhere (the lab's ``dyn:DynamatLab`` sits in
        ``user_individuals.ttl``).

    Returns
    -------
    pathlib.Path or None
        ``None`` when no searched file holds it (a fixture shipped in the
        package's ``class_individuals/``, which the editor never
        rewrites).
    """
    filename = individuals_filename(class_uri)
    full = URIRef(str(om.namespace_manager.resolve_prefixed_uri(individual_uri)))
    candidates = [root / filename for root in config.individuals_roots()]
    if any_file:
        candidates += [path for root in config.individuals_roots() if root.is_dir()
                       for path in sorted(root.glob("*.ttl")) if path.name != filename]
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            graph = Graph()
            graph.parse(candidate, format="turtle")
        except Exception as exc:  # unreadable file: not where the entry is
            logger.warning("Could not parse %s while locating individual: %s", candidate, exc)
            continue
        if (full, None, None) in graph:
            return candidate
    return None


# ============================================================================
# Metadata band and stamps
# ============================================================================

def rdf_metadata_triples(
    om: OntologyManager, individual_uri: str, *,
    label: str | None = None, label_lang: str | None = None,
    comment: str | None = None, comment_lang: str | None = None,
) -> list[tuple[URIRef, URIRef, Literal]]:
    """
    The ``rdfs:label`` / ``rdfs:comment`` triples of the metadata band.

    Parameters
    ----------
    om : OntologyManager
        Supplies URI resolution.
    individual_uri : str
        Prefixed or full URI of the entry.
    label, comment : str or None, optional
        The texts; blank ones are skipped.
    label_lang, comment_lang : str or None, optional
        Language tags; ``None`` writes a plain ``xsd:string`` literal.

    Returns
    -------
    list of tuple
        ``(subject, predicate, literal)`` triples.
    """
    subject = om.namespace_manager.resolve_prefixed_uri(individual_uri)
    triples: list[tuple[URIRef, URIRef, Literal]] = []
    for predicate, text, lang in ((RDFS.label, label, label_lang),
                                  (RDFS.comment, comment, comment_lang)):
        if text and text.strip():
            triples.append((subject, predicate, Literal(text.strip(), lang=lang)))
    return triples


def stamp_entity_metadata(
    data: dict[str, Any], class_uri: str, user: str | None,
    existing: Mapping[str, Any] | None,
) -> bool:
    """
    Stamp creation (new entry) or modification (edit) provenance into *data*.

    Parameters
    ----------
    data : dict of str to Any
        Form data; mutated in place
        (:func:`~dynamat.ontology.provenance.apply_provenance_stamps`).
    class_uri : str
        The form's class; :data:`USER_INDEPENDENT_CLASSES` may be saved
        without a user (bootstrap: nothing is stamped).
    user : str or None
        Full URI of the saving ``dyn:User``.
    existing : mapping or None
        ``None`` for a new entry; for an edit, the stored creation stamps
        (kept).

    Returns
    -------
    bool
        ``False`` when there is no user and the class needs one (the
        save must stop); ``True`` otherwise.
    """
    if not user:
        return class_local_name(class_uri or "") in USER_INDEPENDENT_CLASSES
    apply_provenance_stamps(data, user, existing=existing)
    return True
