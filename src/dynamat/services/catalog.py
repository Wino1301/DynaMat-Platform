"""
Headless catalog save: the catalog editor's rules, without the editor.

Role
----
:func:`save_individual` creates or updates one reusable catalog
individual (a material, a bar, a strain gauge, a pulse shaper, a batch,
a user, a bounds card, a process vocabulary term: every class marked
``gui:allowsUserCreation true``) from a dict of property values, holding
it to what the catalog editor (``IndividualManagerWidget``) enforces, so
an agent or a CLI can curate the catalog without hand-writing TTL:

1. **Normalise** the values to the shapes the editor's widgets give
   (:class:`~dynamat.services._form_values.FormValues` in catalog mode:
   measurements with their source and citation, bounds corridors).
2. **Derive** with :class:`~dynamat.ontology.rules.RuleEvaluator`: a
   rule-hidden field is dropped, a calculated one (a bar's
   cross-section) is written from the formula and marked
   ``dc:source "Computed"``, a supplied derived value that disagrees is
   an error.
3. **Provenance**, as the editor: every catalog measurement on a
   ``gui:requiresProvenance`` field must name its source (Literature /
   User / Experimental), may carry a citation, and is stamped with the
   saving user (``dc:contributor``) and a creation date (``dc:created``,
   kept from the stored value on an edit); a ``"Consensus"`` value is
   ``ConsensusRunner``'s and is kept verbatim (with the run nested in
   it, which names its tests), also beside the entry's own value of
   the same field.  The record gets the creation /
   modification stamps (:mod:`dynamat.ontology.provenance`).
4. **Identity and placement** (:mod:`dynamat.ontology.catalog`): the URI
   from the class's identity fields, a duplicate refused, one bounds card
   per material and model, the file routed by the export-control flag
   (an edit that flips it moves the entry between the open and the
   restricted file).
5. **Gate and write**: a bounds card (``dyn:JCParameterBounds`` /
   ``dyn:ZAParameterBounds``) is stamped with the checksum of its values
   (:func:`~dynamat.ontology.card_digest.stamp_card_digest`, as every
   other card writer does), then the candidate graph goes through
   :meth:`~dynamat.gui.parsers.IndividualWriter.validate_individual_graph`
   (the ``InputContract`` save gate: SHACL, storage units, form rules),
   then :class:`~dynamat.gui.parsers.IndividualWriter` appends, updates in
   place, or moves the entry.

``dry_run=True`` (the default) runs everything up to and including the
gate and writes nothing; the result carries the would-be URI, file and
graph.

Ontology Terms
--------------
- ``gui:allowsUserCreation`` -- the catalog classes (the editor's selector)
- ``gui:requiresProvenance`` -- measurements that must carry a source
- ``dc:source`` / ``dc:bibliographicCitation`` / ``dc:contributor`` /
  ``dc:created`` -- a catalog measurement's provenance
- ``prov:wasGeneratedBy`` -- the ``dyn:ConsensusActivity`` nested in a
  ``"Consensus"`` value, which names the tests behind it (kept)
- ``dyn:isExportControlled`` -- routes the entry to the restricted tree
- ``dyn:hasTargetMaterial`` -- one bounds card per material and model
- ``dyn:hasChecksum`` / ``dyn:hasChecksumAlgorithm`` /
  ``dyn:SHA256_ValueDigest`` -- the checksum of a bounds card's values,
  stamped by the service (not a form field)
- ``dyn:hasModel`` -- a batch's FEA models, written by the Model Designer
  (read-only here, kept on update)
- ``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy`` / ``dyn:hasAppVersion`` --
  provenance stamps
- ``dyn:User`` -- the class the ``user`` argument must be an instance of
- ``rdfs:label`` / ``rdfs:comment`` -- the metadata band

Related Modules
---------------
- :mod:`dynamat.ontology.catalog` -- identity, placement and guards
  (shared with the editor)
- :mod:`dynamat.services._form_values` -- normalisation and derivation
- :mod:`dynamat.ontology.provenance` -- the record stamps
- :mod:`dynamat.ontology.card_digest` -- the checksum of a bounds card's
  values
- :mod:`dynamat.gui.parsers.individual_writer` -- the writer and its gate
- :mod:`dynamat.services.catalog_cli` -- ``dynamat catalog``

Notes
-----
**Values in.**  As :func:`dynamat.services.save_specimen` (keys are full
URIs, ``dyn:`` CURIEs or bare local names; a measurement is a number in
the property's ``dyn:hasUnit`` or a dict), plus, on provenanced
measurements, ``"source"`` and ``"citation"``
(``{"value": 7.85, "unit": "unit:GM-PER-CentiM3", "uncertainty": 0.01,
"source": "Literature", "citation": "ASM Handbook"}``), and, on a bounds
card's corridors, ``{"lower_bound", "upper_bound", "unit"}``.  Either
takes ``"role"`` (``"Specified"`` / ``"Measured"`` / ``"Determined"``,
one the property holds), as the editor's role combo: a spec-sheet
rating is Specified, a handbook's measured property Measured; without
it the property's ``dyn:hasValueRole``.  Four
reserved keys: ``"uri"`` (the entry; required on update, on create it
must equal the generated one), ``"rdf:type"`` (the concrete subclass:
required on create for Material and Bar), ``"rdfs:label"`` /
``"rdfs:comment"`` (a string, English, or ``{"text", "lang"}``; ``lang``
``null`` for an untagged literal).

**The record is the whole form.**  On update the values are the
editor's complete state: a field left out is cleared.  Start from
:func:`individual_values` (``dynamat catalog export``).  Triples that are
not the editor's (non-form predicates, a batch's ``dyn:hasModel``, a
``"Consensus"`` value) are kept.

**A bounds card's checksum.**  Every save of a bounds card, create or
update, open or restricted tree, stamps ``dyn:hasChecksum`` with the
checksum of the values it is saved with (its corridors and reference
strain rate; :mod:`dynamat.ontology.card_digest`), in place of the stored
one, so a run that recorded the card's checksum can tell whether the card
changed since.  An update that leaves the values as they were gives the
same checksum.  It is not a form field: it is neither exported nor taken
as input.

**Not the editor's.**  Delete stays in the editor; the service never
pushes to the hub (the editor pushes after its save; the next sync
publishes a CLI save) and never reloads the ontology (the caller does,
before its next save reads the new entry).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rdflib import BNode, Graph, URIRef
from rdflib import Literal as RDFLiteral
from rdflib.namespace import DCTERMS, RDF, RDFS

from dynamat.config import config
from dynamat.ontology import catalog
from dynamat.ontology.card_digest import stamp_card_digest
from dynamat.ontology.provenance import STAMP_PREDICATES, read_creation_stamps
from dynamat.ontology.query.quantity_helpers import BOUNDS_PATTERN
from dynamat.ontology.rules.rule_evaluator import record_values
from dynamat.ontology.types import COMPUTED_SOURCE
from dynamat.services._form_values import (
    FormValues,
    curie as _curie,
    derived_fields as _derived_fields,
    display as _display,
    evaluator_for as _evaluator,
    same_links as _same_links,
)

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager
    from dynamat.ontology.validation import ValidationResult

logger = logging.getLogger(__name__)

_DYN = "https://dynamat.utep.edu/ontology#"
_USER_CLASS = URIRef(_DYN + "User")
_RDF_TYPE_KEYS = ("rdf:type", str(RDF.type))
_LABEL_KEYS = ("rdfs:label", str(RDFS.label))
_COMMENT_KEYS = ("rdfs:comment", str(RDFS.comment))
_URI_KEYS = ("uri",)
# A bounds card's value checksum: the service's, stamped anew on every save.
_CHECKSUM_PREDICATES = (_DYN + "hasChecksum", _DYN + "hasChecksumAlgorithm")
#: Language tag of a label / comment given as a plain string (the
#: editor's language combo opens on English).
DEFAULT_LANGUAGE = "en"

Mode = Literal["create", "update"]


@dataclass(frozen=True)
class CatalogSaveResult:
    """
    Outcome of one :func:`save_individual` call.

    Attributes
    ----------
    individual_uri : str or None
        Full URI of the entry (generated on create); ``None`` when it
        could not be determined.
    class_uri : str or None
        Full URI of the form class (``dyn:Material``, ``dyn:Bar``, ...).
    rdf_type : str or None
        Full URI of the class written as ``rdf:type`` (the concrete
        subclass for Material / Bar).
    mode : {"create", "update"}
        The requested mode.
    dry_run : bool
        ``True`` when nothing was to be written.
    written : bool
        ``True`` when the file was written (never on a dry run).
    ttl_path : pathlib.Path or None
        The individuals file the entry is (or would be) in.
    moved_from : pathlib.Path or None
        The file an export-control flip moves the entry out of.
    restricted : bool
        ``True`` when *ttl_path* is in the restricted (never synced) tree.
    values : dict of str to Any
        Full property URI to the value written (stamps included).
    derived : dict of str to Any
        The subset of :attr:`values` the rules produced.
    graph : rdflib.Graph or None
        The entry's triples as the gate saw them (and the file gets).
    gate : ValidationResult or None
        The save gate's report; ``None`` when an error stopped the save
        before the gate.
    errors : tuple of str
        Why the save cannot proceed.
    warnings : tuple of str
        Non-blocking notes.
    """

    individual_uri: str | None
    class_uri: str | None
    rdf_type: str | None
    mode: Mode
    dry_run: bool
    written: bool = False
    ttl_path: Path | None = None
    moved_from: Path | None = None
    restricted: bool = False
    values: dict[str, Any] = field(default_factory=dict)
    derived: dict[str, Any] = field(default_factory=dict)
    graph: Graph | None = None
    gate: ValidationResult | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """``True`` when there are no errors and the gate passed."""
        return not self.errors and self.gate is not None and bool(self.gate.conforms)

    @property
    def gate_violations(self) -> list[Any]:
        """The gate's blocking issues (empty without a gate report)."""
        return list(self.gate.violations) if self.gate is not None else []

    @property
    def turtle(self) -> str:
        """:attr:`graph` as Turtle (empty without a graph)."""
        return self.graph.serialize(format="turtle") if self.graph is not None else ""


# ============================================================================
# Public API
# ============================================================================

def save_individual(
    class_uri: str | None,
    values: Mapping[str, Any],
    user: str | None,
    mode: Mode = "create",
    dry_run: bool = True,
    *,
    ontology_manager: OntologyManager | None = None,
) -> CatalogSaveResult:
    """
    Create or update one catalog individual under the catalog editor's rules.

    Parameters
    ----------
    class_uri : str or None
        The class (full URI or ``dyn:`` CURIE): a user-creatable class
        (``dyn:Material``) or one of its subclasses (``dyn:SteelAlloy``,
        which then also names the ``rdf:type``).  ``None``: taken from the
        values' ``"rdf:type"``, or on update from the stored entry.
    values : mapping of str to Any
        Field values and the reserved keys (module Notes).
    user : str or None
        The saving ``dyn:User`` (full URI or CURIE): stamped as creator /
        modifier and as each measurement's ``dc:contributor``.  Required,
        except for ``dyn:User`` and ``dyn:Laboratory`` (bootstrap: the
        first user and their lab are authored before any user exists;
        nothing is stamped then).
    mode : {"create", "update"}, optional
        ``"create"`` (default) adds a new entry; ``"update"`` rewrites the
        one ``values["uri"]`` names.
    dry_run : bool, optional
        ``True`` (default): run everything up to and including the gate,
        write nothing.
    ontology_manager : OntologyManager or None, optional
        Loaded ontology; ``None`` loads one (once per process).

    Returns
    -------
    CatalogSaveResult
        Never raises for bad input: problems are in ``errors``.

    Raises
    ------
    ValueError
        *mode* is not ``"create"`` or ``"update"`` (a programming error).
    """
    if mode not in ("create", "update"):
        raise ValueError(f"mode must be 'create' or 'update', not {mode!r}")
    from dynamat.services.specimens import _ontology_manager  # the one process-wide manager

    return _CatalogSave(_ontology_manager(ontology_manager), mode, dry_run).run(
        class_uri, values, user)


def individual_values(
    individual_uri: str, *, ontology_manager: OntologyManager | None = None,
) -> dict[str, Any]:
    """
    A stored catalog entry as :func:`save_individual` input, ready to edit.

    Parameters
    ----------
    individual_uri : str
        Full URI or ``dyn:`` CURIE of the entry.
    ontology_manager : OntologyManager or None, optional
        Loaded ontology; ``None`` loads one (once per process).

    Returns
    -------
    dict of str to Any
        ``"uri"``, ``"rdf:type"``, ``"rdfs:label"`` / ``"rdfs:comment"``
        (when set) and every editor field the entry stores except the
        ones the rules derive (a bar's cross-section), as JSON-ready
        values: an individual is a ``dyn:`` CURIE, a measurement
        ``{"value", "unit", "uncertainty", "source", "citation", "role"}``
        (the keys it has; a list of them where a ``"Consensus"`` value
        stands beside the entry's own), a corridor ``{"lower_bound",
        "upper_bound", "unit", "role"}``.  The contributor / created
        stamps are left out (the service stamps them).  Read from the
        user-catalog file that holds the entry (the triples an update
        rewrites); an entry shipped with the package is read from the
        loaded ontology.

    Raises
    ------
    LookupError
        No such individual, or it is not of a catalog class.
    """
    from dynamat.services.specimens import _ontology_manager

    om = _ontology_manager(ontology_manager)
    node = URIRef(str(om.namespace_manager.resolve_prefixed_uri(individual_uri)))
    rdf_type = _stored_type(om, node)
    form_class = catalog.catalog_form_class(om, rdf_type) if rdf_type else None
    if form_class is None:
        raise LookupError(f"{_curie(str(node))} is not a catalog individual")
    # The user-catalog file the entry lives in (what an update rewrites);
    # the merged graph only for an entry shipped with the package.
    graph = om.graph
    located = catalog.locate_individual_file(om, form_class, str(node), any_file=True)
    if located is not None:
        graph = Graph()
        graph.parse(located, format="turtle")
    evaluator = _evaluator(om)
    fields = evaluator.form_fields(form_class)
    stored = record_values(graph, node)
    derived = _derived_fields(evaluator.evaluate(form_class, stored))
    out: dict[str, Any] = {"uri": _curie(str(node)), "rdf:type": _curie(rdf_type)}
    for key, predicate in (("rdfs:label", RDFS.label), ("rdfs:comment", RDFS.comment)):
        literal = graph.value(node, predicate)
        if isinstance(literal, RDFLiteral):
            out[key] = (str(literal) if literal.language == DEFAULT_LANGUAGE
                        else {"text": str(literal), "lang": literal.language})
    for prop, value in stored.items():
        if prop in fields and prop not in derived:
            out[_curie(prop)] = _json_value(value)
    return out


# ============================================================================
# The save
# ============================================================================

class _CatalogSave:
    """One :func:`save_individual` call: accumulates errors and warnings."""

    def __init__(self, om: OntologyManager, mode: Mode, dry_run: bool) -> None:
        self.om = om
        self.mode = mode
        self.dry_run = dry_run
        self.evaluator = _evaluator(om)
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.form_class: str | None = None
        self.rdf_type: str | None = None
        self.uri: str | None = None

    # -- entry -----------------------------------------------------------

    def run(self, class_uri: str | None, values: Mapping[str, Any],
            user: str | None) -> CatalogSaveResult:
        values = dict(values)
        given_uri = self._pop(values, _URI_KEYS)
        given_type = self._pop(values, _RDF_TYPE_KEYS)
        label = self._text(self._pop(values, _LABEL_KEYS), "rdfs:label")
        comment = self._text(self._pop(values, _COMMENT_KEYS), "rdfs:comment")
        if given_uri:
            self.uri = self._full(str(given_uri))

        stored_node, stored_graph, located = None, None, None
        if self.mode == "update":
            if not self.uri:
                self.errors.append("Update needs 'uri' to name the entry")
                return self._result()
            stored_node = URIRef(self.uri)
            if _stored_type(self.om, stored_node) is None:
                self.errors.append(f"No catalog entry {_curie(self.uri)}")
                return self._result()
        if not self._resolve_class(class_uri, given_type, stored_node):
            return self._result()
        user_uri = self._user(user)
        form = FormValues(self.om, self.evaluator, self.form_class, label="catalog",
                          errors=self.errors, warnings=self.warnings, catalog=True)

        stored: dict[str, Any] = {}
        if self.mode == "update":
            located = catalog.locate_individual_file(
                self.om, self.form_class, self.uri, any_file=True)
            if located is None:
                self.errors.append(
                    f"{_curie(self.uri)} is not in the user catalog "
                    f"({config.USER_INDIVIDUALS_DIR} or {config.RESTRICTED_INDIVIDUALS_DIR}); "
                    f"entries shipped with the package are not edited here")
                return self._result()
            stored_graph = Graph()
            try:
                stored_graph.parse(located, format="turtle")
            except Exception as exc:  # any parser failure: the file cannot be rewritten
                self.errors.append(f"{located} cannot be read: {exc}")
                return self._result()
            stored = record_values(stored_graph, stored_node)
        consensus = self._take_consensus(form, values, stored)

        supplied = form.normalise(values)
        if self.errors:
            return self._result()
        outcome = form.evaluate(supplied)
        final, derived = form.derive(supplied, outcome, _curie(self.uri or "new entry"))
        if self.errors:
            return self._result(values=final, derived=derived)
        if self.mode == "create":
            self.uri = self._new_uri(final, label, given_uri)
            if self.uri is None:
                return self._result(values=final, derived=derived)

        kept = self._kept_triples(final, supplied, stored, stored_graph, user_uri, consensus)
        self._provenance(final, derived, stored, user_uri)
        conflict = catalog.conflicting_bounds_card(
            self.om, self.form_class, final, self.uri if self.mode == "update" else None)
        if conflict:
            self.errors.append(
                f"A {catalog.class_local_name(self.form_class)} card already targets "
                f"{_display(final.get(_DYN + 'hasTargetMaterial'))} ({_curie(conflict)}): "
                f"keep one corridor per material; update that card instead")
        if not final and not label and not comment:
            self.errors.append("Nothing to save: no field, label or comment is filled")
        if self.errors:
            return self._result(values=final, derived=derived)

        data = dict(final)
        existing = None
        if stored_graph is not None:
            existing = read_creation_stamps(stored_graph, stored_node)
        if not catalog.stamp_entity_metadata(data, self.form_class, user_uri, existing):
            return self._result(values=final, derived=derived)   # no user: reported by _user
        derived = {prop: value for prop, value in derived.items() if prop in data}

        target = catalog.individual_output_path(self.om, self.form_class, data)
        path, moved_from = target, None
        if located is not None:
            if located.parent == target.parent:
                path = located                  # stays in the file that holds it
            else:
                moved_from = located            # export-control flip: move the entry
        return self._write(data, derived, label, comment, kept, path, moved_from)

    # -- class / user / URI ----------------------------------------------

    def _resolve_class(self, class_uri: str | None, given_type: Any,
                       stored_node: URIRef | None) -> bool:
        """Set the form class and the concrete ``rdf:type``; ``False`` on an error."""
        stored_type = _stored_type(self.om, stored_node) if stored_node is not None else None
        named = class_uri or given_type or stored_type
        if not named:
            self.errors.append("No class: pass class_uri or an 'rdf:type'")
            return False
        self.form_class = catalog.catalog_form_class(self.om, self._full(str(named)))
        if self.form_class is None:
            creatable = ", ".join(_curie(c) for c in catalog.user_creatable_classes(self.om))
            self.errors.append(f"{_curie(self._full(str(named)))} is not a catalog class "
                               f"(gui:allowsUserCreation): {creatable}")
            return False
        subclasses = [self._full(uri) for _, uri in
                      catalog.concrete_subclasses(self.om, self.form_class)]
        candidates = [self._full(str(t)) for t in (given_type, class_uri) if t]
        concrete = next((t for t in candidates if t != self.form_class), None)
        if not subclasses:
            if concrete is not None:
                self.errors.append(f"{_curie(concrete)} is not {_curie(self.form_class)}: "
                                   f"its entries are typed {_curie(self.form_class)}")
                return False
            self.rdf_type = self.form_class
        else:
            self.rdf_type = concrete or (stored_type if stored_type in subclasses else None)
            if self.rdf_type not in subclasses:
                choices = ", ".join(_curie(s) for s in subclasses)
                what = _curie(self.rdf_type) if self.rdf_type else "no rdf:type"
                self.errors.append(f"{_curie(self.form_class)} entries are typed by a "
                                   f"subclass ({what} given): one of {choices}")
                return False
        if stored_type is not None and catalog.catalog_form_class(
                self.om, stored_type) != self.form_class:
            self.errors.append(f"{_curie(self.uri)} is a {_curie(stored_type)}, "
                               f"not a {_curie(self.form_class)}")
            return False
        return True

    def _user(self, user: str | None) -> str | None:
        if not user or not str(user).strip():
            if catalog.class_local_name(self.form_class) not in catalog.USER_INDEPENDENT_CLASSES:
                self.errors.append(
                    "No user: every catalog entry names who created it (dyn:hasCreatedBy) "
                    "and who last modified it (dyn:hasModifiedBy); pass the dyn:User URI")
            return None
        uri = self._full(str(user).strip())
        if (URIRef(uri), RDF.type, _USER_CLASS) not in self.om.graph:
            self.errors.append(f"{_curie(uri)} is not a known dyn:User")
        return uri

    def _new_uri(self, final: dict[str, Any], label: tuple[str, str | None] | None,
                 given: Any) -> str | None:
        """The generated URI of a new entry; a duplicate or a mismatch is an error."""
        generated = self._full(catalog.generate_individual_uri(
            self.om, self.form_class, final, actual_class_uri=self.rdf_type,
            label=label[0] if label else None))
        if given and self._full(str(given)) != generated:
            self.errors.append(f"'uri' {_curie(self._full(str(given)))} is not the URI the "
                               f"identity fields give ({_curie(generated)}); leave it out")
            return None
        if (URIRef(generated), None, None) in self.om.graph:
            where = catalog.locate_individual_file(
                self.om, self.form_class, generated, any_file=True)
            self.errors.append(
                f"{_curie(generated)} already exists in the catalog"
                f"{f' ({where})' if where else ' (shipped with the package)'}: "
                f"update it instead, or change its identity fields / label")
            return None
        return generated

    # -- provenance ------------------------------------------------------

    def _provenance(self, final: dict[str, Any], derived: dict[str, Any],
                    stored: dict[str, Any], user: str | None) -> None:
        """
        The editor's catalog-measurement provenance, applied to *final* in place.

        Every provenanced measurement written needs a source
        (:func:`~dynamat.ontology.catalog.missing_source_fields`, the
        editor's check); the user picks Literature / User / Experimental,
        ``"Computed"`` is the rules' mark and ``"Consensus"`` is
        ConsensusRunner's.  Each one is stamped as the editor stamps its
        provenanced widgets: ``contributor`` = the saving user,
        ``created`` = the stored value's date on an edit, else today.
        """
        fields = self.evaluator.form_fields(self.form_class)
        provenanced = [prop for prop, meta in fields.items()
                       if getattr(meta, "requires_provenance", False) and not meta.is_bounds]
        missing = catalog.missing_source_fields(final, provenanced)
        if missing:
            self.errors.append(
                "Source category is required for every catalog measurement you fill in "
                f"({' / '.join(catalog.SOURCE_CATEGORIES)}): {', '.join(missing)}")
        for prop in provenanced:
            entry = final.get(prop)
            if not isinstance(entry, dict) or not entry.get("source"):
                continue
            source = entry["source"]
            if source == catalog.CONSENSUS_SOURCE:
                self.errors.append(
                    f"{_curie(prop)}: \"Consensus\" values are written by ConsensusRunner, "
                    f"not entered")
                continue
            if source == COMPUTED_SOURCE and prop not in derived:
                self.errors.append(f"{_curie(prop)}: \"Computed\" marks a value the form "
                                   f"rules derive; this field is entered")
                continue
            if source not in catalog.SOURCE_CATEGORIES and source != COMPUTED_SOURCE:
                self.errors.append(f"{_curie(prop)}: unknown source {source!r} "
                                   f"({' / '.join(catalog.SOURCE_CATEGORIES)})")
                continue
            if user:
                entry["contributor"] = user
            previous = next(iter(catalog.own_values(stored.get(prop))), None)
            created = previous.get("created") if isinstance(previous, dict) else None
            entry["created"] = created or date.today()

    def _take_consensus(self, form: FormValues, values: dict[str, Any],
                        stored: dict[str, Any]) -> dict[str, bool]:
        """
        Fields holding a stored ``"Consensus"`` value, which is taken out of *values*.

        ``ConsensusRunner`` owns them: an update keeps the stored value
        verbatim (the run nested in it too).  Supplying it
        back as exported (``"source": "Consensus"``) is fine.  Where it is
        the field's only value, any other one is an error.

        A field may also hold the entry's own value (a steel's Literature
        wave speed beside the consensus one).  That one is the user's: it
        stays in *values* when supplied, alone or in the exported list,
        and is cleared when the field is left out.  Supplying only the
        Consensus value changes neither.

        Returns
        -------
        dict of str to bool
            Field to whether every stored value is kept (``True``) or the
            Consensus one alone.
        """
        own = {}
        for prop, value in stored.items():
            values_of = value if isinstance(value, list) else [value]
            if len(others := catalog.own_values(values_of)) < len(values_of):
                own[prop] = others
        keep_all = {prop: not others for prop, others in own.items()}
        for key in list(values):
            prop = form.uri(str(key).strip())
            if prop not in own:
                continue
            raw = values.pop(key)
            if raw in (None, "", []):
                continue
            given = catalog.own_values(raw)
            if not given:
                keep_all[prop] = True
            elif not own[prop]:
                self.errors.append(
                    f"{_curie(prop)} holds a \"Consensus\" value, owned by ConsensusRunner; "
                    f"an update keeps it (re-run the consensus to change it)")
            elif len(given) > 1:
                self.errors.append(f"{_curie(prop)} takes one value beside the "
                                   f"\"Consensus\" one, not {len(given)}")
            else:
                values[key] = given[0]
        return keep_all

    def _kept_triples(self, final: dict[str, Any], supplied: dict[str, Any],
                      stored: dict[str, Any], stored_graph: Graph | None,
                      user: str | None, consensus: dict[str, bool]) -> list[tuple]:
        """
        Stored triples an update keeps, with their blank-node trees.

        Everything the editor does not govern (non-form predicates), the
        read-only links other tools write (a batch's ``dyn:hasModel``), a
        ``"Consensus"`` measurement, and, for a bootstrap save without a
        user, the stamps.  Governed: the form fields, the label and
        comment, ``rdf:type``, the stamps and a bounds card's checksum
        (:meth:`_value_stamp` writes it anew).  Removes the kept fields
        from *final*; a supplied value that would change one is an error.
        """
        if stored_graph is None:
            for prop in self._linked_fields():
                if prop in final:
                    self.errors.append(f"{_curie(prop)} is written by another tool, "
                                       f"not entered on a new catalog entry")
            return []
        node = URIRef(self.uri)
        fields = self.evaluator.form_fields(self.form_class)
        governed = set(fields) | {str(RDFS.label), str(RDFS.comment), str(RDF.type)}
        if user:
            governed |= set(STAMP_PREDICATES)
        if self._bounds_card:
            governed |= set(_CHECKSUM_PREDICATES)
        keep_props = {prop for prop, every in consensus.items() if every}
        for prop in self._linked_fields():
            if prop in supplied and not _same_links(supplied[prop], stored.get(prop)):
                self.errors.append(
                    f"{_curie(prop)} is written by another tool; an update keeps the "
                    f"stored value ({_display(stored.get(prop))}), not {_display(supplied[prop])}")
            keep_props.add(prop)
        for prop in keep_props:
            final.pop(prop, None)
        triples: list[tuple] = []
        for predicate, obj in stored_graph.predicate_objects(node):
            prop = str(predicate)
            kept = prop in keep_props or (
                prop in consensus
                and str(stored_graph.value(obj, DCTERMS.source)) == catalog.CONSENSUS_SOURCE)
            if prop in governed and not kept:
                continue
            triples.append((node, predicate, _copy_tree(stored_graph, obj, triples)))
        return triples

    def _linked_fields(self) -> set[str]:
        """Read-only fields no rule derives: links another tool writes (``dyn:hasModel``)."""
        rules = self.evaluator.constraints_for_class(self.form_class)
        derived = {r.calculation_target for r in rules if r.calculation_target}
        derived |= {r.generation_target for r in rules if r.generation_target}
        derived |= {p for r in rules for p, _ in (r.populate_fields or [])}
        return {prop for prop, meta in self.evaluator.form_fields(self.form_class).items()
                if meta.is_read_only and prop not in derived}

    # -- write -----------------------------------------------------------

    def _write(self, data: dict[str, Any], derived: dict[str, Any],
               label: tuple[str, str | None] | None, comment: tuple[str, str | None] | None,
               kept: list[tuple], path: Path, moved_from: Path | None) -> CatalogSaveResult:
        from dynamat.gui.parsers import IndividualWriter  # Qt-free; see services README

        writer = IndividualWriter(self.om)
        extra = catalog.rdf_metadata_triples(
            self.om, self.uri,
            label=label[0] if label else None, label_lang=label[1] if label else None,
            comment=comment[0] if comment else None,
            comment_lang=comment[1] if comment else None,
        ) + kept
        graph = writer.build_individual_graph(self.rdf_type, self.uri, data)
        for triple in extra:
            graph.add(triple)
        if self._bounds_card:
            extra += self._value_stamp(graph)
        gate = writer.validate_individual_graph(graph)
        common = dict(values=data, derived=derived, graph=graph, gate=gate,
                      ttl_path=path, moved_from=moved_from)
        if gate.has_blocking_issues() or self.dry_run:
            return self._result(**common)
        try:
            if self.mode == "create":
                writer.write_individual(self.rdf_type, self.uri, data, path,
                                        extra_triples=extra)
            elif moved_from is not None:
                writer.delete_individual(self.uri, moved_from)
                writer.write_individual(self.rdf_type, self.uri, data, path,
                                        extra_triples=extra)
            else:
                writer.update_individual(self.uri, data, path, extra_triples=extra,
                                         class_uri=self.rdf_type)
        except (OSError, ValueError) as exc:   # the writer's refusals and I/O failures
            self.errors.append(f"Write failed: {exc}")
            return self._result(**common)
        return self._result(written=True, **common)

    @property
    def _bounds_card(self) -> bool:
        """Whether the entry is a bounds card, whose values the save checksums."""
        return catalog.class_local_name(self.form_class or "") in catalog.BOUNDS_CARD_SUFFIXES

    def _value_stamp(self, graph: Graph) -> list[tuple]:
        """
        Stamp the checksum of the card's values on *graph*; return its triples.

        *graph* holds the card as it is saved (an update's stored stamp is
        governed, so not in it).  The triples go to the writer with the
        other extra triples, which is how they reach the file.  A card
        without a value gets none (as every card writer).
        """
        node = URIRef(self.uri)
        stamp_card_digest(graph, node)
        return [(node, URIRef(prop), obj) for prop in _CHECKSUM_PREDICATES
                for obj in graph.objects(node, URIRef(prop))]

    # -- helpers ---------------------------------------------------------

    def _full(self, text: str) -> str:
        if "://" in text:
            return text
        if ":" in text:
            return str(self.om.namespace_manager.resolve_prefixed_uri(text))
        return _DYN + text

    @staticmethod
    def _pop(values: dict[str, Any], keys: tuple[str, ...]) -> Any:
        found = None
        for key in keys:
            if key in values:
                found = values.pop(key)
        return found

    def _text(self, raw: Any, key: str) -> tuple[str, str | None] | None:
        """A label / comment as ``(text, lang)``; ``None`` when blank."""
        if raw is None:
            return None
        if isinstance(raw, Mapping):
            unknown = set(raw) - {"text", "lang"}
            if unknown or "text" not in raw:
                self.errors.append(f"{key}: a dict takes 'text' and 'lang'")
                return None
            text, lang = str(raw.get("text") or "").strip(), raw.get("lang")
        else:
            text, lang = str(raw).strip(), DEFAULT_LANGUAGE
        return (text, str(lang) if lang else None) if text else None

    def _result(self, **kw: Any) -> CatalogSaveResult:
        ttl_path = kw.pop("ttl_path", None)
        return CatalogSaveResult(
            individual_uri=self.uri, class_uri=self.form_class, rdf_type=self.rdf_type,
            mode=self.mode, dry_run=self.dry_run, ttl_path=ttl_path,
            restricted=ttl_path is not None and ttl_path.parent == config.RESTRICTED_INDIVIDUALS_DIR,
            values=dict(kw.pop("values", None) or {}),
            derived=dict(kw.pop("derived", None) or {}),
            errors=tuple(self.errors), warnings=tuple(self.warnings), **kw,
        )


# ============================================================================
# Module helpers
# ============================================================================

def _stored_type(om: OntologyManager, node: URIRef | None) -> str | None:
    """The most specific catalog-class ``rdf:type`` of *node* (``None`` if not one)."""
    if node is None:
        return None
    types = [str(t) for t in om.graph.objects(node, RDF.type) if isinstance(t, URIRef)]
    catalog_types = [t for t in types if catalog.catalog_form_class(om, t) is not None]
    if not catalog_types:
        return None
    for candidate in catalog_types:            # a subclass beats its parent
        if not any(other != candidate and (URIRef(other), RDFS.subClassOf, URIRef(candidate))
                   in om.graph for other in catalog_types):
            return candidate
    return catalog_types[0]


def _copy_tree(graph: Graph, obj: Any, out: list[tuple]) -> Any:
    """*obj*, with a blank node's whole tree copied into *out* under fresh blank nodes."""
    if not isinstance(obj, BNode):
        return obj
    copy = BNode()
    for predicate, child in graph.predicate_objects(obj):
        out.append((copy, predicate, _copy_tree(graph, child, out)))
    return copy


def _json_value(value: Any) -> Any:
    """A stored value as JSON-ready :func:`save_individual` input (provenance kept)."""
    if isinstance(value, list):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        if value.get("pattern") == BOUNDS_PATTERN:
            out = {"lower_bound": value.get("lower_bound"), "upper_bound": value.get("upper_bound")}
            if value.get("unit"):
                out["unit"] = _curie(value["unit"])
            if value.get("role"):
                out["role"] = value["role"]
            return out
        out = {"value": value.get("value"), "unit": _curie(value.get("unit") or "")}
        for key in ("uncertainty", "source", "citation", "role"):
            if value.get(key):
                out[key] = value[key]
        return out
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str) and value.startswith(_DYN):
        return _curie(value)
    return value
