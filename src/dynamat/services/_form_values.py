"""
Form values without the form: normalise and derive one record's fields.

Role
----
The input half every headless save service shares.  :class:`FormValues`
holds one form class's fields (``RuleEvaluator.form_fields``) and turns
caller-supplied values into the shapes that form's widgets produce
(:meth:`FormValues.normalise`), then applies the ``gui:`` rules to them
(:meth:`FormValues.derive`): hidden fields dropped, calculated fields
written from the formula and marked ``dc:source "Computed"``, read-only
populated fields copied, and a supplied derived value that disagrees with
the derived one reported as an error, judged by
:func:`~dynamat.ontology.rule_conformance.check_record` (the save gate's
own comparison).  :mod:`dynamat.services.specimens` (``dyn:Specimen``),
:mod:`dynamat.services.shpb_tests` (``dyn:SHPBCompression``) and
:mod:`dynamat.services.catalog` (the catalog classes) all run on it, so
the services accept the same value shapes and refuse the same things.

Ontology Terms
--------------
- ``dyn:hasUnit`` -- the unit of a bare number given for a measurement
- ``gui:Constraint`` -- the rules :meth:`FormValues.derive` applies
- ``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy`` / ... -- provenance
  stamps, never accepted from a caller (``STAMP_PREDICATES``)

Related Modules
---------------
- :mod:`dynamat.ontology.rules.rule_evaluator` -- :class:`RuleEvaluator`,
  :func:`widget_kind`
- :mod:`dynamat.ontology.rule_conformance` -- :func:`check_record`
- :mod:`dynamat.services.specimens`, :mod:`dynamat.services.shpb_tests`,
  :mod:`dynamat.services.catalog` -- the callers

Notes
-----
Value shapes (both services): keys are full property URIs, ``dyn:``
CURIEs or bare local names; an individual is a full URI, a CURIE or a
bare local name; a measurement is a number (in the property's
``dyn:hasUnit``) or a dict ``{"value", "unit", "uncertainty"}`` whose
unit converts to it.  A zero measurement, a zero number on a field whose
minimum is 0 (the spinbox default; a field with a negative
``dyn:hasMinValue``, such as a shift search bound, keeps its 0), an
unchecked box, an empty string and ``"(Select...)"`` mean "not filled",
as on a form (``FormDataHandler._is_placeholder_value``: a spinbox still
at its minimum).  ``keep_zeros=True`` (the SHPB service's analysis
forms) keeps a zero number: on the wizard's form a zero something set
(an ontology default, a loaded record, a rule, the operator) is saved
since 2026-10-16, and a stored or given analysis zero (a fitness weight,
the segment sign tolerance) is such a choice.

**Catalog mode** (``FormValues(..., catalog=True)``, the catalog editor's
fields): a measurement on a ``gui:requiresProvenance`` field also takes
``"source"`` and ``"citation"``; any other key is refused, and
``"contributor"`` / ``"created"`` are the service's to stamp.  A bounds
corridor (a field whose class shape makes it ``is_bounds``, e.g. a
``dyn:JCParameterBounds`` card's ``dyn:hasJCYieldStrength``) is a dict
``{"lower_bound", "upper_bound", "unit"}``, converted to the property's
``dyn:hasUnit``; both bounds ``0`` mean "not filled", a lower bound not
below the upper is an error.  Outside catalog mode a bounds field is
refused, as before.

**Value role** (both modes): a measurement or corridor dict may carry
``"role"`` (``"Specified"`` / ``"Measured"`` / ``"Determined"``,
:mod:`dynamat.ontology.value_roles`), as the catalog editor's role
combo and every form's loaded value do.  It must be one of the roles
the property holds (``dyn:hasValueRoleOrder``, else its
``dyn:hasValueRole``); without it the writer gives the entry role, or
the property's ``dyn:hasLiteratureValueRole`` to a "Literature" value.
:func:`json_value` exports it, so an export, update round trip keeps a
stored Determined value Determined.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

from rdflib import Graph

from dynamat.ontology.core.namespace_manager import NamespaceManager
from dynamat.ontology.provenance import STAMP_PREDICATES
from dynamat.ontology.query.quantity_helpers import BOUNDS_PATTERN, QUANTITY_VALUE_PATTERN
from dynamat.ontology.rule_conformance import check_record
from dynamat.ontology.rules.rule_evaluator import RuleEvaluator, RuleOutcome, widget_kind
from dynamat.ontology.types import COMPUTED_SOURCE
from dynamat.ontology.value_roles import ROLES, role_class

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager
    from dynamat.ontology.schema.metadata import PropertyMetadata

logger = logging.getLogger(__name__)

DYN = "https://dynamat.utep.edu/ontology#"
_UNIT = "http://qudt.org/vocab/unit/"

# The combo placeholder a form treats as "nothing selected".
PLACEHOLDER = "(Select...)"

# Separator for several values of a multi-valued field given as one string (CSV).
MULTI_SEPARATOR = ";"

#: Keys a catalog measurement dict may carry: the value itself, the
#: provenance the caller states, and the read-back keys a form adds.
_CATALOG_QV_KEYS = frozenset({"value", "unit", "uncertainty", "source", "citation", "role"})
_CATALOG_BOUNDS_KEYS = frozenset({"lower_bound", "upper_bound", "unit", "role"})
_FORM_READBACK_KEYS = frozenset({"pattern", "unit_symbol", "quantity_kind"})
#: Measurement provenance the catalog service stamps itself.
_STAMPED_QV_KEYS = frozenset({"contributor", "created"})

_TRUE_WORDS = frozenset({"true", "1", "yes", "y"})
_FALSE_WORDS = frozenset({"false", "0", "no", "n"})


def _take_role(meta: PropertyMetadata | None, raw: Any, data: dict[str, Any]) -> None:
    """
    Check a given value role and set it on *data*; drop an empty one.

    Raises
    ------
    ValueError
        If the role is not a role word, or not one the property holds.
    """
    given = raw.get("role") if isinstance(raw, Mapping) else None
    role = str(given or "").strip()
    data.pop("role", None)
    if not role:
        return
    try:
        role_class(role)
    except ValueError:
        raise ValueError(f"unknown role {role!r} ({' / '.join(ROLES)})") from None
    held = tuple(getattr(meta, "value_role_order", ()) or ())
    if held and role not in held:
        raise ValueError(f"role {role!r} is not one this property holds ({' / '.join(held)})")
    data["role"] = role


def evaluator_for(om: OntologyManager) -> RuleEvaluator:
    """The save gate's evaluator for *om* (shares its rule and metadata caches)."""
    from dynamat.ontology.input_contract import get_cached_contract

    evaluator = get_cached_contract(om).rule_evaluator
    return evaluator if evaluator is not None else RuleEvaluator(om)


class FormValues:
    """
    One form class's fields: supplied values normalised, then derived.

    Problems are appended to the caller's *errors* / *warnings* lists
    (shared by reference), so a service accumulates every finding of a
    save before it reports.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology (prefixes, unit conversion).
    evaluator : RuleEvaluator
        The rule evaluator (see :func:`evaluator_for`).
    class_uri : str
        Full URI of the form class.
    label : str
        Record noun for messages ("specimen", "SHPB test").
    errors, warnings : list of str
        Where findings go.
    catalog : bool, optional
        Catalog mode (module Notes): provenance keys on provenanced
        measurements and bounds corridors are accepted.
    keep_zeros : bool, optional
        A zero number is a value, not "not filled" (module Notes).  The
        SHPB service's analysis forms (detection, segmentation,
        alignment): a stored or given ``dyn:hasFBCWeight`` 0 is a
        choice, as on the wizard's form, where a zero something set is
        saved (``data_handler.is_value_set``).
    zero_measurements : frozenset of str, optional
        Under *keep_zeros*, the measurement fields whose 0 is a value too
        (the SHPB detection bounds, the sign tolerance); on any other
        measurement a 0 stays "not filled".
    """

    def __init__(
        self, om: OntologyManager, evaluator: RuleEvaluator, class_uri: str, *,
        label: str, errors: list[str], warnings: list[str], catalog: bool = False,
        keep_zeros: bool = False, zero_measurements: frozenset[str] = frozenset(),
    ) -> None:
        self.om = om
        self.evaluator = evaluator
        self.class_uri = class_uri
        self.label = label
        self.errors = errors
        self.warnings = warnings
        self.catalog = catalog
        self.keep_zeros = keep_zeros
        self.zero_measurements = zero_measurements
        self.fields: dict[str, PropertyMetadata] = evaluator.form_fields(class_uri)

    # -- normalisation ---------------------------------------------------

    def normalise(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Supplied values -> full-URI keys and the shapes the form's widgets give."""
        out: dict[str, Any] = {}
        for key, raw in values.items():
            prop = self.uri(str(key).strip())
            if prop in STAMP_PREDICATES:
                self.errors.append(f"{curie(prop)} is set by the service (provenance stamp)")
                continue
            meta = self.fields.get(prop)
            if meta is None:
                self.errors.append(f"{curie(prop) if ':' in prop else key} is not a "
                                   f"{self.label} form field")
                continue
            try:
                value = self.coerce(prop, meta, raw)
            except (TypeError, ValueError) as exc:
                self.errors.append(f"{curie(prop)}: {exc}")
                continue
            if value is not None:
                out[prop] = value
        return out

    def coerce(self, prop: str, meta: PropertyMetadata, raw: Any) -> Any:
        """One value in the shape the field's widget reads back; ``None`` = not filled."""
        if raw is None or (isinstance(raw, str) and raw.strip() in ("", PLACEHOLDER)):
            return None
        kind = widget_kind(meta)
        if kind == "measurement":
            return self._measurement(prop, meta, raw)
        if kind == "object_multi":
            items = raw if isinstance(raw, (list, tuple)) else str(raw).split(MULTI_SEPARATOR)
            uris = [self.uri(str(i).strip()) for i in items
                    if str(i).strip() not in ("", PLACEHOLDER)]
            return uris or None
        if isinstance(raw, (list, tuple)):
            if len(raw) != 1:
                raise ValueError(f"takes one value, got {len(raw)}")
            return self.coerce(prop, meta, raw[0])
        if kind in ("object_combo", "combo") and meta.data_type == "object":
            return self.uri(str(raw).strip())
        if kind == "checkbox":
            # A form reads an unchecked box as unfilled and never saves it.
            return as_bool(raw) or None
        if kind == "double_spinbox":
            number = float(raw)
            return None if self._unfilled_zero(meta, number) else number
        if kind == "spinbox":
            number = float(raw)
            if number != int(number):
                raise ValueError(f"expects a whole number, got {raw!r}")
            return None if self._unfilled_zero(meta, number) else int(number)
        if kind == "date" or meta.data_type == "date":
            return as_iso_date(raw)
        return str(raw).strip()

    def _unfilled_zero(self, meta: PropertyMetadata, number: float) -> bool:
        """A zero at a 0 spinbox minimum reads as not filled, unless ``keep_zeros``."""
        return not self.keep_zeros and number == _spinbox_minimum(meta) == 0

    def _measurement(self, prop: str, meta: PropertyMetadata, raw: Any) -> dict[str, Any] | None:
        if meta.is_bounds:
            if not self.catalog:
                raise ValueError("bounds corridors are not entered through this service")
            return self._bounds(prop, raw)
        unit = self.evaluator.storage_unit(prop)
        if isinstance(raw, Mapping):
            if "value" not in raw:
                raise ValueError("a measurement dict needs a 'value'")
            data = self._catalog_keys(meta, raw) if self.catalog else dict(raw)
            data["value"] = float(data["value"])
            data["unit"] = self.unit(str(data.get("unit") or unit or ""))
            uncertainty = data.get("uncertainty")
            data["uncertainty"] = float(uncertainty) if uncertainty not in (None, "") else None
        else:
            data = {"value": float(raw), "unit": unit, "uncertainty": None}
        data["pattern"] = QUANTITY_VALUE_PATTERN
        if data["value"] == 0 and not (self.keep_zeros and prop in self.zero_measurements):
            self.warnings.append(f"{curie(prop)} = 0 is read as not filled (as on the form)")
            return None
        if not data["unit"]:
            raise ValueError("no unit given and the property declares no dyn:hasUnit")
        _take_role(meta, raw, data)  # before the unit check, which runs the writer
        self._check_unit(prop, data)
        return data

    def _catalog_keys(self, meta: PropertyMetadata, raw: Mapping[str, Any]) -> dict[str, Any]:
        """A catalog measurement dict reduced to its known keys; others are refused."""
        stamped = sorted(_STAMPED_QV_KEYS & set(raw))
        if stamped:
            raise ValueError(f"{' / '.join(stamped)} are stamped by the service")
        unknown = sorted(set(raw) - _CATALOG_QV_KEYS - _FORM_READBACK_KEYS)
        if unknown:
            raise ValueError(f"unknown measurement key(s) {', '.join(unknown)} "
                             f"(value, unit, uncertainty, source, citation, role)")
        data = {k: v for k, v in raw.items() if k in _CATALOG_QV_KEYS}
        for key in ("source", "citation"):
            text = str(data.pop(key, None) or "").strip()
            if not text:
                continue
            if not getattr(meta, "requires_provenance", False):
                raise ValueError(f"takes no {key}: it is not a provenanced catalog measurement")
            data[key] = text
        return data

    def _bounds(self, prop: str, raw: Any) -> dict[str, Any] | None:
        """A bounds corridor ``{"lower_bound", "upper_bound", "unit"}`` in the storage unit."""
        if not isinstance(raw, Mapping):
            raise ValueError("a bounds corridor is a dict {lower_bound, upper_bound, unit}")
        unknown = sorted(set(raw) - _CATALOG_BOUNDS_KEYS - _FORM_READBACK_KEYS)
        if unknown:
            raise ValueError(f"unknown bounds key(s) {', '.join(unknown)} "
                             f"(lower_bound, upper_bound, unit, role)")
        if "lower_bound" not in raw or "upper_bound" not in raw:
            raise ValueError("a bounds corridor needs 'lower_bound' and 'upper_bound'")
        lower, upper = float(raw["lower_bound"]), float(raw["upper_bound"])
        if lower == 0 and upper == 0:
            self.warnings.append(f"{curie(prop)} = [0, 0] is read as not filled")
            return None
        storage = self.evaluator.storage_unit(prop)
        given = self.unit(str(raw.get("unit") or "")) or None
        if given and storage and given != storage:
            from dynamat.ontology.qudt import QUDTConverter

            converter = QUDTConverter(self.om.qudt_manager)
            try:
                if converter.resolve_si_unit_for(given) != converter.resolve_si_unit_for(storage):
                    raise ValueError("the units measure different quantity kinds")
                lower = converter.convert(lower, given, storage)
                upper = converter.convert(upper, given, storage)
            except Exception as exc:  # any converter failure: the corridor cannot be stored
                raise ValueError(f"unit {curie(given)} cannot be stored in "
                                 f"{curie(storage)}: {exc}") from exc
        if lower >= upper:
            raise ValueError(f"lower_bound ({lower:g}) must be below upper_bound ({upper:g})")
        data: dict[str, Any] = {"lower_bound": lower, "upper_bound": upper,
                                "pattern": BOUNDS_PATTERN}
        unit = storage or given
        if unit:
            data["unit"] = unit
        _take_role(self.fields.get(prop), raw, data)
        return data

    def _check_unit(self, prop: str, data: dict[str, Any]) -> None:
        """Refuse a unit the writer could not store in ``dyn:hasUnit`` (it would drop it)."""
        from dynamat.gui.parsers import rdf_core  # Qt-free; see services README

        try:
            rdf_core.create_quantity_value(
                Graph(), data, prop, self.om.graph, self.om.namespace_manager,
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"unit {curie(data['unit'])} cannot be stored: {exc}") from exc

    # -- derivation ------------------------------------------------------

    def evaluate(self, supplied: dict[str, Any]) -> RuleOutcome:
        """Run the class's rules over *supplied*; a rule that failed is a warning."""
        outcome = self.evaluator.evaluate(self.class_uri, supplied)
        for rule_uri, message in outcome.errors:
            self.warnings.append(f"Rule {curie(rule_uri)} not evaluated: {message}")
        return outcome

    def derive(
        self, supplied: dict[str, Any], outcome: RuleOutcome, focus: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Final field values per the rules; supplied derived values are checked.

        Parameters
        ----------
        supplied : dict
            Normalised values (:meth:`normalise`).
        outcome : RuleOutcome
            :meth:`evaluate` over *supplied*.
        focus : str
            Record label in the conformance messages.

        Returns
        -------
        tuple of (dict, dict)
            ``(final, derived)``: every field the record stores, and the
            subset the rules produced (calculated fields carry
            ``source = "Computed"``; read-only populated fields).
        """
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
                        f"{curie(prop)} dropped: the form rules hide it for this record")
                continue
            try:
                coerced = self.coerce(prop, meta, value)
            except (TypeError, ValueError) as exc:
                self.errors.append(f"{curie(prop)} (derived): {exc}")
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

    # -- URIs ------------------------------------------------------------

    def uri(self, text: str) -> str:
        """Full URI of a full URI, a CURIE or a bare ``dyn:`` local name."""
        if "://" in text:
            return text
        if ":" in text:
            try:
                return str(self.om.namespace_manager.resolve_prefixed_uri(text))
            except Exception as exc:  # unknown prefix: report the text as given
                logger.debug("Unresolvable CURIE %s: %s", text, exc)
                return text
        return DYN + text

    @staticmethod
    def unit(text: str) -> str:
        """Full QUDT unit URI of a unit given as a URI, a ``unit:`` CURIE or a local name."""
        return NamespaceManager.normalize_qudt_uri(text) if text else text


# ============================================================================
# Value helpers
# ============================================================================

def _spinbox_minimum(meta: PropertyMetadata) -> float:
    """A numeric field's spinbox minimum: ``dyn:hasMinValue``, else 0 (``WidgetFactory``'s default)."""
    return float(meta.min_value) if meta.min_value is not None else 0.0


def as_bool(raw: Any) -> bool:
    """``True`` / ``False`` from a bool or a yes/no word; anything else is a ``ValueError``."""
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in _TRUE_WORDS:
        return True
    if text in _FALSE_WORDS:
        return False
    raise ValueError(f"expects true or false, got {raw!r}")


def as_iso_date(raw: Any) -> str:
    """ISO ``YYYY-MM-DD`` from a date, a datetime or an ISO string."""
    if isinstance(raw, datetime):
        return raw.date().isoformat()
    if isinstance(raw, date):
        return raw.isoformat()
    text = str(raw).strip()
    try:
        return date.fromisoformat(text[:10]).isoformat()
    except ValueError as exc:
        raise ValueError(f"expects an ISO date (YYYY-MM-DD), got {raw!r}") from exc


def curie(uri: str) -> str:
    """``dyn:`` / ``unit:`` CURIE of a platform URI, else the text."""
    text = str(uri)
    for base, prefix in ((DYN, "dyn:"), (_UNIT, "unit:")):
        if text.startswith(base):
            return prefix + text[len(base):]
    return text


def derived_fields(outcome: RuleOutcome) -> set[str]:
    """Fields the rules compute, or copy read-only, for a record (left out of an export)."""
    derived = {target for target, calc in outcome.calculations.items()
               if calc.status != "not_applicable"}
    derived |= {prop for prop, pop in outcome.populations.items() if pop.read_only}
    return derived


def same_links(supplied: Any, stored: Any) -> bool:
    """Whether two link values (one URI or a list) name the same individuals."""
    def as_set(value: Any) -> set[str]:
        return {str(v) for v in (value if isinstance(value, list) else [value])} if value else set()
    return as_set(supplied) == as_set(stored)


def display(value: Any) -> str:
    """A link value (one URI or a list) for a message."""
    if isinstance(value, list):
        return ", ".join(curie(v) for v in value) or "none"
    return curie(value) if value else "none"


def json_value(value: Any) -> Any:
    """A ``record_values`` value as JSON-ready input for a save service."""
    if isinstance(value, list):
        return [json_value(v) for v in value]
    if isinstance(value, dict):
        if value.get("pattern") == BOUNDS_PATTERN:
            return {k: v for k, v in value.items() if k != "pattern"}
        out = {"value": value.get("value"), "unit": curie(value.get("unit") or "")}
        if value.get("uncertainty"):
            out["uncertainty"] = value["uncertainty"]
        if value.get("role"):
            out["role"] = value["role"]
        return out
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, str) and value.startswith(DYN):
        return curie(value)
    return value
