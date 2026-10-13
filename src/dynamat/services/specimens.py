"""
Headless specimen save: the specimen form's rules, without the form.

Role
----
:func:`save_specimen` creates or updates one ``dyn:Specimen`` record
from a dict of property values, holding it to exactly what the specimen
form enforces, so an agent or a CLI can enter specimens without
hand-writing TTL:

1. **Normalise** the supplied values to the shapes the form's widgets
   produce (property URIs, individual URIs, measurement dicts in a
   compatible unit, floats, booleans, ISO dates).
2. **Derive** with :class:`~dynamat.ontology.rules.RuleEvaluator`: the
   ``gui:`` rules decide which fields are hidden (dropped, as the form
   never saves a hidden field), which are calculated (written from the
   formula, marked ``dc:source "Computed"``), which are copied read-only
   from a selected individual (a batch, a phase description) and which
   pattern the ID must match.  A supplied derived value that disagrees
   with the derived one is an error, judged by
   :func:`~dynamat.ontology.rule_conformance.check_record` (the save
   gate's own comparison, so the same tolerance: relative ``1e-5`` /
   absolute ``1e-6``, uncertainty to 6 significant figures).
3. **Create**: allocate the ID with
   :func:`~dynamat.sync.specimen_ids.next_specimen_sequence` (unless one
   is supplied), route the bundle by the material's
   ``dyn:isExportControlled`` flag, refuse an ID whose folder exists in
   either specimen root, stamp creation provenance, strip batch-owned
   predicates, write through
   :meth:`~dynamat.gui.parsers.InstanceWriter.write_instance` (the
   ``InputContract`` save gate), then create ``raw/`` and
   ``processed/``.
4. **Update**: rewrite only the predicates the specimen form governs
   (its fields plus the provenance stamps) through
   :meth:`~dynamat.gui.parsers.InstanceWriter.update_instance`, and keep
   every other triple on the record: the links other writers own
   (:data:`LINKED_RECORD_GROUPS`, ``dyn:hasSimulation``) and anything
   not on the form.

5. **Claim** (an applied create only): push the new bundle to the hub,
   as the form does after a save
   (:func:`~dynamat.sync.specimen_ids.claim_specimen_id`), and report
   ``"confirmed"`` / ``"contested"`` / ``"provisional"`` (``"local"``
   when sync is off or the bundle is export-controlled).  A contested
   ID is reported, not changed, unless ``renumber=True``: then the
   bundle is renumbered to the next free ID with the form's reconcile
   path (:func:`~dynamat.sync.specimen_ids.renumber_specimen`) and
   claimed again.  An update is not pushed here; the next sync (the
   app's exit flush, or ``SyncManager.sync_out``) publishes it.

``dry_run=True`` (the default) runs every step up to and including the
gate and writes nothing.

Ontology Terms
--------------
- ``dyn:Specimen`` -- the record class; its form fields come from
  ``OntologyManager.get_class_metadata_for_form``
- ``dyn:hasSpecimenID`` -- the generated identifier (``gui:specimen_c001``)
- ``dyn:hasMaterial`` / ``dyn:isExportControlled`` -- export-control routing
- ``dyn:hasSpecimenBatchID`` -- batch link; batch-owned predicates are
  stripped (``strip_batch_owned_for_export``)
- ``dyn:hasSHPBCompressionTest`` / ``dyn:hasModel`` /
  ``dyn:hasSimulation`` -- links owned by other writers, kept on update
- ``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy`` / ``dyn:hasAppVersion`` --
  provenance stamps (:mod:`dynamat.ontology.provenance`)
- ``dyn:User`` -- the class the ``user`` argument must be an instance of
- ``gui:Constraint`` -- every rule applied, via :class:`RuleEvaluator`

Related Modules
---------------
- :mod:`dynamat.ontology.rules` -- :class:`RuleEvaluator`, the derivation
- :mod:`dynamat.ontology.rule_conformance` -- :func:`check_record`, the
  supplied-vs-derived comparison
- :mod:`dynamat.ontology.provenance` -- the stamps
- :mod:`dynamat.sync.specimen_ids` -- the ID allocator, the hub claim
  and the contested-ID renumber
- :mod:`dynamat.ontology.query.export_control` -- the root for a new bundle
- :mod:`dynamat.gui.parsers.instance_writer` -- the writer and its gate

Notes
-----
**Values in.**  Keys are full property URIs, ``dyn:`` CURIEs or bare
local names (``hasOriginalDiameter``).  An individual is a full URI, a
CURIE or a bare local name.  A measurement is a number (in the
property's ``dyn:hasUnit``) or a dict ``{"value", "unit",
"uncertainty"}`` whose unit converts to it.  A zero measurement or
number, an unchecked box (``false``), an empty string and
``"(Select...)"`` mean "not filled", as on the form, which never saves
them.
Provenance stamps are never accepted: the service sets them.

**The record is the whole form.**  In update mode the supplied values
are the form's complete state: a governed field left out is cleared,
as saving the form with an emptied field clears it.  Export a record
with :func:`specimen_values` to start from its stored state.

**What is not the form's.**  The form is interactive; three of its
behaviours have no meaning here and are not reproduced: the overwrite
prompt (an existing ID is an error; the form asks, then passes
``overwrite=True``), the "Save anyway?" dialog for warnings (warnings are
reported), and a date widget's default of today (an unsupplied date
stays unset).

**The form is a caller.**  ``SpecimenFormWidget.save_specimen`` collects
its widgets' values and calls :func:`save_specimen` (``dry_run=False``,
``claim=False``: it claims on a worker thread), keeping its dialogs; so
the GUI and the CLI write the same record from the same values
(``tests/services/test_gui_equivalence.py``).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from dynamat.config import config
from dynamat.ontology.core.namespace_manager import NamespaceManager
from dynamat.ontology.provenance import (
    STAMP_PREDICATES,
    MissingUserError,
    apply_provenance_stamps,
    read_creation_stamps,
)
from dynamat.ontology.query.batch_inheritance import strip_batch_owned_for_export
from dynamat.ontology.query.export_control import specimens_root_for_material
from dynamat.ontology.query.quantity_helpers import BOUNDS_PATTERN, QUANTITY_VALUE_PATTERN
from dynamat.ontology.rule_conformance import check_record
from dynamat.ontology.rules.rule_evaluator import (
    RuleEvaluator,
    RuleOutcome,
    record_values,
    widget_kind,
)
from dynamat.ontology.types import COMPUTED_SOURCE
from dynamat.sync.specimen_ids import (
    claim_specimen_id,
    material_code_of,
    next_free_specimen_id,
    renumber_specimen,
)

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager
    from dynamat.sync.manager import SyncManager
    from dynamat.ontology.schema.metadata import PropertyMetadata
    from dynamat.ontology.validation import ValidationResult

logger = logging.getLogger(__name__)

_DYN = "https://dynamat.utep.edu/ontology#"
SPECIMEN_CLASS = _DYN + "Specimen"
HAS_SPECIMEN_ID = _DYN + "hasSpecimenID"
HAS_MATERIAL = _DYN + "hasMaterial"
_USER_CLASS = URIRef(_DYN + "User")

#: Form groups whose fields link records other writers own (the SHPB
#: wizard's tests, the Model Designer's FEA models).  The specimen form
#: locks them on a loaded specimen; an update keeps their stored values.
LINKED_RECORD_GROUPS: tuple[str, ...] = ("TestHistory", "GeometryModels")

# The combo placeholder the form treats as "nothing selected".
_PLACEHOLDER = "(Select...)"

# Separator for several values of a multi-valued field given as one string (CSV).
_MULTI_SEPARATOR = ";"

_TRUE_WORDS = frozenset({"true", "1", "yes", "y"})
_FALSE_WORDS = frozenset({"false", "0", "no", "n"})

Mode = Literal["create", "update"]

#: Renumber-and-reclaim rounds a contested create gets with ``renumber=True``
#: (each round takes the next free local ID; a repeat contest means another
#: workstation is claiming the same code at the same time).
_MAX_RENUMBER_ATTEMPTS = 3

# Environment variable that vetoes any hub traffic (the test suite sets it).
_NO_SYNC_ENV = "DYNAMAT_NO_SYNC"


@dataclass(frozen=True)
class SaveResult:
    """
    Outcome of one :func:`save_specimen` call.

    Attributes
    ----------
    specimen_id : str or None
        The record's ID (allocated on create when none was supplied);
        ``None`` when it could not be determined.
    mode : {"create", "update"}
        The requested mode.
    dry_run : bool
        ``True`` when nothing was to be written.
    written : bool
        ``True`` when the TTL was written (never on a dry run).
    ttl_path : pathlib.Path or None
        The specimen TTL the save writes (or would write).
    folder : pathlib.Path or None
        The specimen bundle folder.
    restricted : bool
        ``True`` when the bundle is (or would be) in the export-controlled
        restricted tree.
    values : dict of str to Any
        Full property URI to the value written (or that would be),
        stamps included, batch-owned predicates stripped.  On update,
        only the governed predicates.
    derived : dict of str to Any
        The subset of :attr:`values` the rules produced: calculated
        fields, read-only populated fields that are stored (batch-owned
        ones are stripped, so they are not listed), an allocated ID.
    gate : ValidationResult or None
        The save gate's report (SHACL, storage units, form rules);
        ``None`` when an error stopped the save before the gate.
    errors : tuple of str
        Why the save cannot proceed (bad input, a supplied derived value
        that disagrees, an existing ID, no user, ...).
    warnings : tuple of str
        Non-blocking notes (a hidden field dropped, a zero measurement
        read as unfilled, ...).
    claim : str
        Hub ID claim of an applied create: ``"confirmed"`` (the hub took
        the push), ``"contested"`` (the hub already holds the ID),
        ``"provisional"`` (hub unreachable; retried at the next sync),
        ``"local"`` (sync off, or the restricted tree, which is never
        synced); ``"not_attempted"`` for a dry run, an update or a
        failed save.
    renumbered_from : str or None
        The contested ID a ``renumber=True`` create moved away from
        (:attr:`specimen_id` is the new one).
    """

    specimen_id: str | None
    mode: Mode
    dry_run: bool
    written: bool = False
    ttl_path: Path | None = None
    folder: Path | None = None
    restricted: bool = False
    values: dict[str, Any] = field(default_factory=dict)
    derived: dict[str, Any] = field(default_factory=dict)
    gate: ValidationResult | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    claim: str = "not_attempted"
    renumbered_from: str | None = None

    @property
    def ok(self) -> bool:
        """``True`` when there are no errors and the gate passed."""
        return not self.errors and self.gate is not None and bool(self.gate.conforms)

    @property
    def gate_violations(self) -> list[Any]:
        """The gate's blocking issues (empty without a gate report)."""
        return list(self.gate.violations) if self.gate is not None else []


# ============================================================================
# Ontology manager / evaluator
# ============================================================================

_DEFAULT_ONTOLOGY_MANAGER: OntologyManager | None = None


def _ontology_manager(ontology_manager: OntologyManager | None) -> OntologyManager:
    """The given manager, else one process-wide manager loaded on first use."""
    global _DEFAULT_ONTOLOGY_MANAGER
    if ontology_manager is not None:
        return ontology_manager
    if _DEFAULT_ONTOLOGY_MANAGER is None:
        from dynamat.ontology import OntologyManager

        _DEFAULT_ONTOLOGY_MANAGER = OntologyManager()
    return _DEFAULT_ONTOLOGY_MANAGER


def _evaluator(om: OntologyManager) -> RuleEvaluator:
    """The save gate's evaluator for *om* (shares its rule and metadata caches)."""
    from dynamat.ontology.input_contract import get_cached_contract

    evaluator = get_cached_contract(om).rule_evaluator
    return evaluator if evaluator is not None else RuleEvaluator(om)


# ============================================================================
# Public API
# ============================================================================

def save_specimen(
    values: Mapping[str, Any],
    user: str,
    mode: Mode = "create",
    dry_run: bool = True,
    renumber: bool = False,
    *,
    ontology_manager: OntologyManager | None = None,
    sync_manager: SyncManager | None = None,
    claim: bool = True,
    overwrite: bool = False,
) -> SaveResult:
    """
    Create or update one specimen record under the specimen form's rules.

    Parameters
    ----------
    values : mapping of str to Any
        The specimen's field values (see the module Notes for accepted
        keys and value shapes).  Calculated, populated and generated
        fields may be left out: they are derived.  On update,
        ``dyn:hasSpecimenID`` names the record and the mapping is the
        form's complete state.
    user : str
        URI (full or ``dyn:`` CURIE) of the ``dyn:User`` saving; stamped
        as ``dyn:hasCreatedBy`` (create) or ``dyn:hasModifiedBy``
        (update).  Required, so a record written without the GUI carries
        the same provenance chain.
    mode : {"create", "update"}, optional
        ``"create"`` (default) writes a new record; ``"update"`` rewrites
        an existing one's governed predicates.
    dry_run : bool, optional
        ``True`` (default): run everything up to and including the save
        gate, write nothing, and report what would be written.
    renumber : bool, optional
        ``False`` (default): a contested hub ID is reported
        (``claim == "contested"``) and left as is.  ``True``: the new
        bundle is renumbered to the next free ID and claimed again.
    ontology_manager : OntologyManager or None, optional
        Loaded ontology; ``None`` loads one (once per process).
    sync_manager : SyncManager or None, optional
        Hub sync manager for the claim.  ``None`` builds one when the
        machine opted in to sync (``Config.SYNC_ENABLED``) and
        ``DYNAMAT_NO_SYNC`` is unset, as the main window does; otherwise
        no claim runs (``"local"``).
    claim : bool, optional
        ``False`` skips the hub claim (``claim == "not_attempted"``).  The
        specimen form passes it: it claims on a worker thread instead, so
        a slow hub never blocks the window.
    overwrite : bool, optional
        Create only.  ``True`` lets a new record replace an existing
        bundle with the same ID (written fresh, with fresh creation
        stamps, in the folder that already holds it).  The specimen form
        passes it after the user confirms its "Saving will OVERWRITE it"
        prompt; the CLI never does, so there an existing ID is an error.

    Returns
    -------
    SaveResult
        Never raises for bad input: problems are in ``errors`` and the
        gate report in ``gate``.

    Raises
    ------
    ValueError
        *mode* is not ``"create"`` or ``"update"`` (a programming error).
    """
    if mode not in ("create", "update"):
        raise ValueError(f"mode must be 'create' or 'update', not {mode!r}")
    om = _ontology_manager(ontology_manager)
    return _SpecimenSave(
        om, mode, dry_run, renumber, sync_manager, claim_id=claim, overwrite=overwrite,
    ).run(values, user)


def _default_sync_manager() -> SyncManager | None:
    """A hub manager when the machine opted in to sync, else ``None`` (main window's rule)."""
    if not config.SYNC_ENABLED or os.environ.get(_NO_SYNC_ENV):
        return None
    from dynamat.sync import SyncManager

    return SyncManager()


def specimen_values(
    specimen_id: str, *, ontology_manager: OntologyManager | None = None,
) -> dict[str, Any]:
    """
    Read a stored specimen's form-field values, ready to edit and update.

    Parameters
    ----------
    specimen_id : str
        The specimen ID (``DYNML-A356-0001``); its folder is looked up in
        both specimen roots.
    ontology_manager : OntologyManager or None, optional
        Loaded ontology; ``None`` loads one (once per process).

    Returns
    -------
    dict of str to Any
        ``dyn:`` CURIE -> JSON-ready value for every specimen-form field
        the record stores, except the ones the rules derive (calculated
        fields, read-only fields copied from a batch or a phase
        description): an edit of an input then re-derives them instead
        of contradicting a stale copy.  An individual is a ``dyn:``
        CURIE, a measurement ``{"value", "unit", "uncertainty"}``, a
        multi-valued field a list.  :func:`save_specimen` accepts it as
        is; the ID is kept, so it names the record to update.

    Raises
    ------
    FileNotFoundError
        No specimen TTL for *specimen_id*.
    """
    om = _ontology_manager(ontology_manager)
    ttl = _ttl_path(config.resolve_specimen_dir(specimen_id), specimen_id)
    if not ttl.exists():
        raise FileNotFoundError(f"No specimen record for {specimen_id}: {ttl}")
    graph = Graph()
    graph.parse(ttl, format="turtle")
    node = _specimen_node(graph, specimen_id, om)
    if node is None:
        raise FileNotFoundError(f"{ttl} holds no dyn:Specimen")
    evaluator = _evaluator(om)
    fields = evaluator.form_fields(SPECIMEN_CLASS)
    stored = record_values(graph, node)
    derived = _derived_fields(evaluator.evaluate(SPECIMEN_CLASS, stored))
    return {
        _curie(prop): _json_value(value)
        for prop, value in stored.items() if prop in fields and prop not in derived
    }


def _derived_fields(outcome: RuleOutcome) -> set[str]:
    """Fields the rules compute, or copy read-only, for this record (left out of an export)."""
    derived = {target for target, calc in outcome.calculations.items()
               if calc.status != "not_applicable"}
    derived |= {prop for prop, pop in outcome.populations.items() if pop.read_only}
    return derived


# ============================================================================
# The save
# ============================================================================

class _SpecimenSave:
    """One :func:`save_specimen` call: accumulates errors and warnings."""

    def __init__(
        self, om: OntologyManager, mode: Mode, dry_run: bool, renumber: bool,
        sync_manager: SyncManager | None, *, claim_id: bool = True, overwrite: bool = False,
    ) -> None:
        self.om = om
        self.mode = mode
        self.dry_run = dry_run
        self.renumber = renumber
        self.sync_manager = sync_manager
        self.claim_id = claim_id
        self.overwrite = overwrite
        self.evaluator = _evaluator(om)
        self.fields: dict[str, PropertyMetadata] = self.evaluator.form_fields(SPECIMEN_CLASS)
        self.errors: list[str] = []
        self.warnings: list[str] = []

    # -- entry -----------------------------------------------------------

    def run(self, values: Mapping[str, Any], user: str) -> SaveResult:
        user_uri = self._user(user)
        supplied = self._normalise(values)
        if self.errors:
            return self._result(supplied.get(HAS_SPECIMEN_ID))

        outcome = self.evaluator.evaluate(SPECIMEN_CLASS, supplied)
        for rule_uri, message in outcome.errors:
            self.warnings.append(f"Rule {_curie(rule_uri)} not evaluated: {message}")
        final, derived = self._derive(supplied, outcome)
        if self.errors:
            return self._result(supplied.get(HAS_SPECIMEN_ID), values=final, derived=derived)

        if self.mode == "create":
            return self._create(final, derived, outcome, user_uri)
        return self._update(final, derived, user_uri)

    # -- user ------------------------------------------------------------

    def _user(self, user: str) -> str | None:
        if not user or not str(user).strip():
            self.errors.append(str(MissingUserError(
                "No user: every saved record names who created it (dyn:hasCreatedBy) "
                "and who last modified it (dyn:hasModifiedBy); pass the dyn:User URI.")))
            return None
        uri = self._uri(str(user).strip())
        if (URIRef(uri), RDF.type, _USER_CLASS) not in self.om.graph:
            self.errors.append(f"{_curie(uri)} is not a known dyn:User")
        return uri

    # -- normalisation ---------------------------------------------------

    def _normalise(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Supplied values -> full-URI keys and the shapes the form's widgets give."""
        out: dict[str, Any] = {}
        for key, raw in values.items():
            prop = self._uri(str(key).strip())
            if prop in STAMP_PREDICATES:
                self.errors.append(f"{_curie(prop)} is set by the service (provenance stamp)")
                continue
            meta = self.fields.get(prop)
            if meta is None:
                self.errors.append(f"{_curie(prop) if ':' in prop else key} is not a "
                                   f"specimen form field")
                continue
            try:
                value = self._coerce(prop, meta, raw)
            except (TypeError, ValueError) as exc:
                self.errors.append(f"{_curie(prop)}: {exc}")
                continue
            if value is not None:
                out[prop] = value
        return out

    def _coerce(self, prop: str, meta: PropertyMetadata, raw: Any) -> Any:
        """One value in the shape the field's widget reads back; ``None`` = not filled."""
        if raw is None or (isinstance(raw, str) and raw.strip() in ("", _PLACEHOLDER)):
            return None
        kind = widget_kind(meta)
        if kind == "measurement":
            return self._measurement(prop, meta, raw)
        if kind == "object_multi":
            items = raw if isinstance(raw, (list, tuple)) else str(raw).split(_MULTI_SEPARATOR)
            uris = [self._uri(str(i).strip()) for i in items
                    if str(i).strip() not in ("", _PLACEHOLDER)]
            return uris or None
        if isinstance(raw, (list, tuple)):
            if len(raw) != 1:
                raise ValueError(f"takes one value, got {len(raw)}")
            return self._coerce(prop, meta, raw[0])
        if kind in ("object_combo", "combo") and meta.data_type == "object":
            return self._uri(str(raw).strip())
        if kind == "checkbox":
            # The form reads an unchecked box as unfilled and never saves it.
            return _as_bool(raw) or None
        if kind == "double_spinbox":
            return float(raw) or None           # 0 = the spinbox minimum = unfilled
        if kind == "spinbox":
            number = float(raw)
            if number != int(number):
                raise ValueError(f"expects a whole number, got {raw!r}")
            return int(number) or None
        if kind == "date" or meta.data_type == "date":
            return _as_iso_date(raw)
        return str(raw).strip()

    def _measurement(self, prop: str, meta: PropertyMetadata, raw: Any) -> dict[str, Any] | None:
        if meta.is_bounds:
            raise ValueError("bounds corridors are not entered through this service")
        unit = self.evaluator.storage_unit(prop)
        if isinstance(raw, Mapping):
            if "value" not in raw:
                raise ValueError("a measurement dict needs a 'value'")
            data = dict(raw)
            data["value"] = float(data["value"])
            data["unit"] = self._unit(str(data.get("unit") or unit or ""))
            uncertainty = data.get("uncertainty")
            data["uncertainty"] = float(uncertainty) if uncertainty not in (None, "") else None
        else:
            data = {"value": float(raw), "unit": unit, "uncertainty": None}
        data["pattern"] = QUANTITY_VALUE_PATTERN
        if data["value"] == 0:
            self.warnings.append(f"{_curie(prop)} = 0 is read as not filled (as on the form)")
            return None
        if not data["unit"]:
            raise ValueError("no unit given and the property declares no dyn:hasUnit")
        self._check_unit(prop, data)
        return data

    def _check_unit(self, prop: str, data: dict[str, Any]) -> None:
        """Refuse a unit the writer could not store in ``dyn:hasUnit`` (it would drop it)."""
        from dynamat.gui.parsers import rdf_core  # Qt-free; see services README

        try:
            rdf_core.create_quantity_value(
                Graph(), data, prop, self.om.graph, self.om.namespace_manager,
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"unit {_curie(data['unit'])} cannot be stored: {exc}") from exc

    # -- derivation ------------------------------------------------------

    def _derive(
        self, supplied: dict[str, Any], outcome: RuleOutcome,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Final field values per the rules; supplied derived values are checked."""
        focus = str(supplied.get(HAS_SPECIMEN_ID) or "new specimen")
        for finding in check_record(self.evaluator, focus, supplied, outcome):
            path = finding.path
            if path is not None and outcome.is_hidden(path):
                continue                       # masked below, as the form does
            if path is not None and path not in supplied:
                continue                       # a missing derived value is derived
            self.errors.append(finding.message)

        final: dict[str, Any] = {}
        for prop, value in outcome.form_values.items():
            meta = self.fields.get(prop)
            if meta is None:
                continue
            if outcome.is_hidden(prop):
                if prop in supplied:
                    self.warnings.append(
                        f"{_curie(prop)} dropped: the form rules hide it for this record")
                continue
            try:
                coerced = self._coerce(prop, meta, value)
            except (TypeError, ValueError) as exc:
                self.errors.append(f"{_curie(prop)} (derived): {exc}")
                continue
            if coerced is not None:
                final[prop] = coerced

        derived: dict[str, Any] = {}
        for target, calc in outcome.calculations.items():
            if calc.status == "computed" and target in final:
                final[target] = {**final[target], "source": COMPUTED_SOURCE}
                derived[target] = final[target]
        for prop, population in outcome.populations.items():
            if population.read_only and prop in final:
                derived[prop] = final[prop]
        return final, derived

    # -- create ----------------------------------------------------------

    def _create(
        self, final: dict[str, Any], derived: dict[str, Any], outcome: RuleOutcome,
        user: str | None,
    ) -> SaveResult:
        specimen_id = final.get(HAS_SPECIMEN_ID)
        if specimen_id is None:
            specimen_id = self._allocate_id(outcome)
            if specimen_id is None:
                return self._result(None, values=final, derived=derived)
            final[HAS_SPECIMEN_ID] = specimen_id
            derived[HAS_SPECIMEN_ID] = specimen_id

        folder_name = _clean_id(specimen_id)
        existing = config.resolve_specimen_dir(folder_name)
        if existing.exists() and self.overwrite:
            folder = existing                  # the bundle that holds the ID wins
        else:
            folder = specimens_root_for_material(self.om, final.get(HAS_MATERIAL)) / folder_name
        ttl = _ttl_path(folder, folder_name)
        restricted = folder.parent == config.RESTRICTED_SPECIMENS_DIR
        if existing.exists() and not self.overwrite:
            self.errors.append(f"Specimen {specimen_id} already exists: {existing}")
        if self.errors:
            return self._result(specimen_id, values=final, derived=derived,
                                ttl=ttl, folder=folder, restricted=restricted)

        data = dict(final)
        apply_provenance_stamps(data, user, existing=None)
        strip_batch_owned_for_export(data)
        derived = {prop: value for prop, value in derived.items() if prop in data}

        from dynamat.gui.parsers import InstanceWriter  # Qt-free; see services README

        saved, gate = InstanceWriter(self.om).write_instance(
            form_data=data, class_uri=SPECIMEN_CLASS, instance_id=specimen_id,
            output_path=ttl, dry_run=self.dry_run,
        )
        if saved is None:
            return self._result(specimen_id, values=data, derived=derived, ttl=ttl,
                                folder=folder, restricted=restricted, gate=gate)
        _make_data_folders(folder)
        if not self.claim_id:
            return self._result(specimen_id, values=data, derived=derived, ttl=ttl,
                                folder=folder, restricted=restricted, gate=gate, written=True)
        claim, renumbered_from = self._claim(specimen_id, folder, data)
        if renumbered_from is not None:
            specimen_id = data[HAS_SPECIMEN_ID]
            folder = config.resolve_specimen_dir(specimen_id)
            ttl = _ttl_path(folder, specimen_id)
        return self._result(specimen_id, values=data, derived=derived, ttl=ttl,
                            folder=folder, restricted=restricted, gate=gate,
                            written=True, claim=claim, renumbered_from=renumbered_from)

    # -- hub claim -------------------------------------------------------

    def _claim(
        self, specimen_id: str, folder: Path, data: dict[str, Any],
    ) -> tuple[str, str | None]:
        """Claim the new ID at the hub; renumber a contested one when allowed.

        Returns the claim status and the original ID when it was
        renumbered (*data*'s ID is updated in place).
        """
        manager = self.sync_manager if self.sync_manager is not None else _default_sync_manager()
        status, _ = claim_specimen_id(manager, specimen_id, folder)
        original: str | None = None
        attempts = 0
        while status == "contested" and self.renumber and attempts < _MAX_RENUMBER_ATTEMPTS:
            attempts += 1
            code = material_code_of(specimen_id)
            if code is None:
                break
            new_id = next_free_specimen_id(code)
            try:
                folder = renumber_specimen(folder, specimen_id, new_id)
            except Exception as exc:  # rename failure: keep the contested bundle, report it
                logger.error("Renumber %s -> %s failed: %s", specimen_id, new_id, exc)
                self.warnings.append(f"Renumbering {specimen_id} to {new_id} failed: {exc}")
                break
            self.warnings.append(
                f"{specimen_id} was contested at the hub; renumbered to {new_id}")
            original = original or specimen_id
            specimen_id = new_id
            data[HAS_SPECIMEN_ID] = new_id
            status, _ = claim_specimen_id(manager, specimen_id, folder)
        if status == "contested":
            self.warnings.append(
                f"{specimen_id} is already claimed at the hub by another workstation; "
                f"the record is saved locally. Save again with renumber=True "
                f"(CLI: --renumber) to move it to a free ID")
        elif status == "provisional":
            self.warnings.append(
                f"The hub could not be reached; {specimen_id} is saved locally and its "
                f"claim is retried at the next sync")
        return status, original

    def _allocate_id(self, outcome: RuleOutcome) -> str | None:
        """Render the ID generation rule with the next free sequence."""
        generation = outcome.generations.get(HAS_SPECIMEN_ID)
        if generation is None or generation.status != "generated" or not generation.material:
            self.errors.append(
                "No specimen ID supplied and none can be generated: "
                "dyn:hasMaterial (or a batch that sets it) is required")
            return None
        engine = self.evaluator.generation_engine
        specimen_id = engine.generate_with_material_code(
            generation.constraint.generation_template, generation.material,
        )
        if specimen_id is None:
            self.errors.append(
                f"The ID template could not be rendered for {_curie(generation.material)}")
        return specimen_id

    # -- update ----------------------------------------------------------

    def _update(
        self, final: dict[str, Any], derived: dict[str, Any], user: str | None,
    ) -> SaveResult:
        specimen_id = final.get(HAS_SPECIMEN_ID)
        if not specimen_id:
            self.errors.append("Update needs dyn:hasSpecimenID to name the record")
            return self._result(None, values=final, derived=derived)
        folder = config.resolve_specimen_dir(_clean_id(specimen_id))
        ttl = _ttl_path(folder, _clean_id(specimen_id))
        restricted = folder.parent == config.RESTRICTED_SPECIMENS_DIR
        if not ttl.exists():
            self.errors.append(f"No specimen record for {specimen_id}: {ttl}")
            return self._result(specimen_id, values=final, derived=derived,
                                ttl=ttl, folder=folder, restricted=restricted)

        graph = Graph()
        try:
            graph.parse(ttl, format="turtle")
        except Exception as exc:  # any parser failure: the record cannot be updated in place
            self.errors.append(f"{ttl} cannot be read: {exc}")
            return self._result(specimen_id, values=final, derived=derived,
                                ttl=ttl, folder=folder, restricted=restricted)
        node = _specimen_node(graph, specimen_id, self.om)
        if node is None:
            self.errors.append(f"{ttl} holds no dyn:Specimen {specimen_id}")
            return self._result(specimen_id, values=final, derived=derived,
                                ttl=ttl, folder=folder, restricted=restricted)

        stored = record_values(graph, node)
        linked = self._linked_fields()
        for prop in linked:
            if prop in final and not _same_links(final[prop], stored.get(prop)):
                self.errors.append(
                    f"{_curie(prop)} is written by another tool; an update keeps the "
                    f"stored value ({_display(stored.get(prop))}), not {_display(final[prop])}")
        if self.errors:
            return self._result(specimen_id, values=final, derived=derived,
                                ttl=ttl, folder=folder, restricted=restricted)

        data = {prop: value for prop, value in final.items() if prop not in linked}
        apply_provenance_stamps(data, user, existing=read_creation_stamps(graph, node))
        strip_batch_owned_for_export(data)
        derived = {prop: value for prop, value in derived.items() if prop in data}
        governed = (set(self.fields) - linked) | set(STAMP_PREDICATES)
        updates = {prop: data.get(prop) for prop in sorted(governed)}

        from dynamat.gui.parsers import InstanceWriter  # Qt-free; see services README

        saved, gate = InstanceWriter(self.om).update_instance(
            instance_uri=str(node), updates=updates, ttl_file=ttl, dry_run=self.dry_run,
        )
        if saved is not None:
            _make_data_folders(folder)
        return self._result(specimen_id, values=data, derived=derived, ttl=ttl,
                            folder=folder, restricted=restricted, gate=gate,
                            written=saved is not None)

    def _linked_fields(self) -> set[str]:
        """Form fields an update keeps from disk: links other writers own.

        The fields of :data:`LINKED_RECORD_GROUPS`, plus every permanently
        read-only field (``gui:isReadOnly``) no rule derives
        (``dyn:hasModel``, ``dyn:hasSimulation``).
        """
        rules = self.evaluator.constraints_for_class(SPECIMEN_CLASS)
        derived_targets = {r.calculation_target for r in rules if r.calculation_target}
        derived_targets |= {r.generation_target for r in rules if r.generation_target}
        derived_targets |= {p for r in rules for p, _ in (r.populate_fields or [])}
        return {
            prop for prop, meta in self.fields.items()
            if meta.form_group in LINKED_RECORD_GROUPS
            or (meta.is_read_only and prop not in derived_targets)
        }

    # -- helpers ---------------------------------------------------------

    def _uri(self, text: str) -> str:
        """Full URI of a full URI, a CURIE or a bare ``dyn:`` local name."""
        if "://" in text:
            return text
        if ":" in text:
            try:
                return str(self.om.namespace_manager.resolve_prefixed_uri(text))
            except Exception as exc:  # unknown prefix: report the text as given
                logger.debug("Unresolvable CURIE %s: %s", text, exc)
                return text
        return _DYN + text

    def _unit(self, text: str) -> str:
        return NamespaceManager.normalize_qudt_uri(text) if text else text

    def _result(
        self, specimen_id: str | None, *, values: dict[str, Any] | None = None,
        derived: dict[str, Any] | None = None, ttl: Path | None = None,
        folder: Path | None = None, restricted: bool = False,
        gate: ValidationResult | None = None, written: bool = False,
        claim: str = "not_attempted", renumbered_from: str | None = None,
    ) -> SaveResult:
        return SaveResult(
            specimen_id=specimen_id, mode=self.mode, dry_run=self.dry_run,
            written=written, ttl_path=ttl, folder=folder, restricted=restricted,
            values=dict(values or {}), derived=dict(derived or {}), gate=gate,
            errors=tuple(self.errors), warnings=tuple(self.warnings),
            claim=claim, renumbered_from=renumbered_from,
        )


# ============================================================================
# Module helpers
# ============================================================================

def _clean_id(specimen_id: str) -> str:
    """Folder spelling of an ID (spaces and underscores to hyphens), as the form uses."""
    return specimen_id.strip().replace(" ", "-").replace("_", "-")


def _ttl_path(folder: Path, folder_name: str) -> Path:
    return folder / f"{folder_name}_specimen.ttl"


def _specimen_node(graph: Graph, specimen_id: str, om: OntologyManager) -> URIRef | None:
    """The record's node: the ``dyn:Specimen`` whose URI the ID maps to, else the only one."""
    from dynamat.gui.parsers import rdf_core  # Qt-free; see services README

    expected = rdf_core.create_instance_uri(specimen_id, om.namespace_manager)
    specimens = [s for s in graph.subjects(RDF.type, URIRef(SPECIMEN_CLASS))
                 if isinstance(s, URIRef)]
    if expected in specimens:
        return expected
    return specimens[0] if len(specimens) == 1 else None


def _make_data_folders(folder: Path) -> None:
    """Create the bundle's ``raw/`` and ``processed/`` folders (after a successful write)."""
    for name in ("raw", "processed"):
        (folder / name).mkdir(parents=True, exist_ok=True)


def _same_links(supplied: Any, stored: Any) -> bool:
    as_set = lambda v: {str(x) for x in (v if isinstance(v, list) else [v])} if v else set()  # noqa: E731
    return as_set(supplied) == as_set(stored)


def _as_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in _TRUE_WORDS:
        return True
    if text in _FALSE_WORDS:
        return False
    raise ValueError(f"expects true or false, got {raw!r}")


def _as_iso_date(raw: Any) -> str:
    if isinstance(raw, datetime):
        return raw.date().isoformat()
    if isinstance(raw, date):
        return raw.isoformat()
    text = str(raw).strip()
    try:
        return date.fromisoformat(text[:10]).isoformat()
    except ValueError as exc:
        raise ValueError(f"expects an ISO date (YYYY-MM-DD), got {raw!r}") from exc


def _curie(uri: str) -> str:
    """``dyn:`` / ``unit:`` CURIE of a platform URI, else the text."""
    text = str(uri)
    for base, prefix in ((_DYN, "dyn:"), ("http://qudt.org/vocab/unit/", "unit:")):
        if text.startswith(base):
            return prefix + text[len(base):]
    return text


def _display(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(_curie(v) for v in value) or "none"
    return _curie(value) if value else "none"


def _json_value(value: Any) -> Any:
    """A :func:`record_values` value as JSON-ready input for :func:`save_specimen`."""
    if isinstance(value, list):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        if value.get("pattern") == BOUNDS_PATTERN:
            return {k: v for k, v in value.items() if k != "pattern"}
        out = {"value": value.get("value"), "unit": _curie(value.get("unit") or "")}
        if value.get("uncertainty"):
            out["uncertainty"] = value["uncertainty"]
        return out
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, str) and value.startswith(_DYN):
        return _curie(value)
    return value
