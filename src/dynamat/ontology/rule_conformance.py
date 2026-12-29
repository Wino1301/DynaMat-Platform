"""Check stored records against the outcome of the ``gui:`` form rules.

Role
----
The save gate's rule-conformance check.  For every in-scope record of a
data graph whose class has ``gui:Constraint`` rules, it asks
:class:`~dynamat.ontology.rules.rule_evaluator.RuleEvaluator` what the
rules produce for the record's values and reports each difference as a
blocking :class:`~dynamat.ontology.input_contract.ValidationViolation`
(``severity="Violation"``) in the same report as the SHACL results.
:meth:`InputContract.validate_graph` calls it after pyshacl, so the GUI
form save gate, the analysis wizards' export gates and
``dynamat --validate`` all enforce the rules, and a TTL written by any
other writer is held to what the form would have written.

The check is generated from the rules, not written alongside them:
adding or changing a ``gui:`` rule changes what is enforced with no
code change.  Five kinds of finding, each naming the rule as its
``source_shape``:

- **visibility** — a field the rules leave hidden is present (the form
  never saves a hidden field);
- **calculation** — a derived value, or its
  ``qudt:standardUncertainty``, differs from the formula applied to the
  record's stored inputs; or is present although an input is missing or
  no rule deriving it applies (the form clears it); or is missing
  although every input is present;
- **population** — a ``gui:makeReadOnly`` field copied from a selected
  individual holds a different value (or one the individual lacks);
- **generation** — a generated ID does not match its template for the
  record's material (only a ``"generated"`` outcome is checked: the
  form keeps a loaded record's stored ID even when its material is
  absent, so a stored ID with no applicable rule is not a finding);
- **filter** — a value is one the filtered dropdown does not offer.

One difference is information, not a violation (``severity="Info"``):
a stored copy of a catalog value (the target of a
``gui:targetRecordsInput`` rule) that the catalog no longer gives.
See "Recorded inputs" in the Notes.

Ontology Terms
--------------
- ``gui:Constraint`` — every rule; its URI is the result's source shape
- ``gui:makeReadOnly`` — only read-only populations are enforced
- ``qudt:QuantityValue`` / ``qudt:numericValue`` /
  ``qudt:standardUncertainty`` / ``qudt:unit`` — derived values compared
- ``dyn:hasUnit`` — the storage unit both sides are expressed in
- ``gui:targetRecordsInput`` / ``dyn:hasPulseSpeed`` — the record's own
  copy of a catalog value
- ``sh:Violation`` — the severity of every result but a recorded copy's
- ``sh:Info`` — a recorded copy that differs from today's catalog

Related Modules
---------------
- :mod:`dynamat.ontology.input_contract` — runs :func:`check_rule_conformance`
- :mod:`dynamat.services.specimens` — runs :func:`check_record` on the
  values a caller supplies, before writing
- :mod:`dynamat.ontology.rules.rule_evaluator` — computes the
  expected outcome (Qt-free)
- :mod:`dynamat.ontology.rules.condition_evaluator` — class
  membership for filter checks
- :mod:`dynamat.ontology.tree_validation` — attributes the results to
  files for ``dynamat --validate``

Notes
-----
**Tolerance.**  A stored number has been rounded twice on its way to
disk: the form's spinbox rounds to its decimal count (6 by default,
widened by :func:`~dynamat.ontology.core.precision.decimals_for` so a
derived value keeps at least 6 significant figures), and rdflib
serialises an ``xsd:double`` to 7 significant figures (``%.6e``).  A
value computed from the stored inputs therefore differs from the stored
one by up to half a unit in the 6th significant figure (relative
``5e-6``) or half a unit in the 6th decimal (absolute ``5e-7`` in the
storage unit), plus the inputs' own 7-figure rounding carried through
the formula.  :data:`_REL_TOL` and :data:`_ABS_TOL` are twice those
bounds and are combined as in :func:`math.isclose` (the larger wins).

**Uncertainty precision** (decided 2026-10-12).  An uncertainty is
meaningful to 6 significant figures, on screen and on disk: the form's
uncertainty spinbox holds 6 significant figures at any magnitude and
:func:`dynamat.gui.parsers.rdf_core.create_quantity_value` stores
``qudt:standardUncertainty`` rounded to 6 significant figures after
normalising to ``dyn:hasUnit``.  A stored uncertainty matches when it
equals the propagated one rounded the same way
(:func:`~dynamat.ontology.core.precision.round_significant`), within the
same tolerance pair; an absent one counts as ``0``.

**Legacy display-unit allowance.**  Before that rule the form's
uncertainty spinbox kept :data:`_LEGACY_UNCERTAINTY_DECIMALS` decimals
*in the unit it displayed the result in* and was not widened, so a
cross-section derived from a diameter typed in inches was stored as its
``unit:IN2`` uncertainty rounded to 6 decimals (``0.000196 in2`` =
``0.1264514 mm2`` for a propagated ``0.1261702 mm2``).  Records written
that way still pass: a non-zero stored uncertainty also matches when it
equals the propagated one rounded that way in one of the units the
target's widget offers; a zero one never does (see
:meth:`_Checker._legacy_display_rounding`).  Measured on the 2026-10-12
data tree, 18 stored uncertainties (14 ``gui:specimen_c005``, 4
``gui:specimen_c006``) pass only through this branch and would fail the
6-significant-figure rule, so it is kept for legacy data; new writes
never need it.  Trigger to retire it: those 18 records re-saved (or
migrated), after which disabling the branch changes no count.

Measured on the 2026-10-09 data tree (944 files, 1189 stored derived
values): among values that match, the largest difference is 3.2e-4 in
absolute terms (on a value in the hundreds, i.e. relative < 1e-6) and
2.3e-4 relative (``0.002546`` stored for ``0.0025458``, the absolute
bound at work); among directly matching uncertainties, at most 5.0e-7
absolute, the 6th-decimal rounding.  18 non-zero uncertainties pass
only through the legacy display-unit allowance (all specimen
cross-sections from inch-typed diameters).  Everything else that differs differs by
far more than rounding and is reported.

**Recorded inputs** (2026-12-28).  The bar wave speed is a consensus of
the elastic tests, so the catalog value moves as they are added, while a
test's processed series were computed with the speed of the day, which
the record keeps as ``dyn:hasPulseSpeed`` (:mod:`dynamat.mechanical.shpb.regenerate`
rebuilds the series from it).  :func:`check_rule_conformance` therefore
checks a stored test's duration and amplitudes against the speed it
stores, and reports a stored speed (value or uncertainty) that differs
from the catalog's as ``Info``.  So a wrong striker length, velocity,
duration or amplitude is still a violation, and so is a stored speed the
other pulse values do not agree with.  A speed they all agree with but
that belongs to another bar (the incident bar changed by hand) shows
only in that ``Info``, which states the difference in percent.  Before this,
374 of 399 stored tests failed the gate for the catalog's moves alone
(0.7 to 1.1 %).  Values being entered are not affected:
:mod:`dynamat.services` evaluates them against today's catalog.

**Layering.**  The rule engines live in :mod:`dynamat.ontology.rules`
(moved from ``gui/dependencies`` on 2026-10-13), so this module imports
nothing from the GUI package.  :mod:`~dynamat.ontology.input_contract`
still imports it lazily, only when a rule-aware contract validates:
the engines load the SHPB pulse formulas, which a SHACL-only gate does
not need.

Public API
----------
- :func:`check_rule_conformance`
- :func:`check_record`
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from rdflib import BNode, Graph, URIRef
from rdflib.namespace import RDF

from dynamat.ontology.core.namespace_manager import NamespaceManager
from dynamat.ontology.core.precision import round_significant
from dynamat.ontology.input_contract import ValidationViolation
from dynamat.ontology.rules.condition_evaluator import is_instance_of_class
from dynamat.ontology.rules.rule_evaluator import (
    CalculationOutcome,
    RuleEvaluator,
    RuleOutcome,
    record_values,
)

if TYPE_CHECKING:
    from dynamat.ontology.rules.constraint_manager import Constraint

logger = logging.getLogger(__name__)

# Relative tolerance: twice the half-unit of the 6th significant figure
# the form keeps (see module Notes).
_REL_TOL = 1e-5

# Absolute tolerance, in the storage unit: twice the half-unit of the
# 6th decimal the form's spinboxes round to (see module Notes).
_ABS_TOL = 1e-6

# Decimal places the form's uncertainty spinbox kept, in its display
# unit, before uncertainties kept 6 significant figures (2026-10-12);
# only the legacy allowance uses it (see module Notes).
_LEGACY_UNCERTAINTY_DECIMALS = 6

_VIOLATION = "Violation"
_INFO = "Info"


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------


def check_rule_conformance(
    data_graph: Graph,
    evaluator: RuleEvaluator,
    subjects: Iterable[str],
) -> list[ValidationViolation]:
    """
    Compare every in-scope record with what the ``gui:`` rules produce.

    Parameters
    ----------
    data_graph : rdflib.Graph
        The graph being validated (type stubs for referenced catalog
        URIs may be present; only *subjects* are checked).
    evaluator : RuleEvaluator
        Executor of the rules.
    subjects : iterable of str
        Focus nodes in scope (``str`` of a URI or blank node), as the
        SHACL report is scoped.

    Returns
    -------
    list of ValidationViolation
        One ``"Violation"`` per finding (see the module docstring), or
        ``"Info"`` for a recorded catalog value the catalog no longer
        gives, de-duplicated by focus node, path and message.  A record whose
        evaluation raises yields one violation naming the error, since
        its conformance cannot be confirmed.
    """
    nodes = {str(n): n for n in data_graph.subjects() if isinstance(n, (URIRef, BNode))}
    results: list[ValidationViolation] = []
    for key in subjects:
        node = nodes.get(key)
        if node is None:
            continue
        types = [str(t) for t in data_graph.objects(node, RDF.type) if isinstance(t, URIRef)]
        if not types:
            continue
        classes = evaluator.governed_classes(types)
        if not classes:
            continue
        values = record_values(data_graph, node, evaluator.ontology_manager.graph)
        for class_uri in classes:
            try:
                outcome = evaluator.evaluate(class_uri, values, recorded_inputs=True)
            except Exception as exc:  # any evaluator failure leaves the record unconfirmed
                logger.error("Rule evaluation failed for %s as %s", key, class_uri, exc_info=True)
                results.append(ValidationViolation(
                    severity=_VIOLATION, focus_node=key, path=None,
                    message=(f"The form rules for {_short(class_uri)} could not be "
                             f"evaluated on this record: {exc}"),
                ))
                continue
            results.extend(check_record(evaluator, key, values, outcome))
    return _dedupe(results)


def check_record(
    evaluator: RuleEvaluator,
    focus: str,
    values: dict[str, Any],
    outcome: RuleOutcome,
) -> list[ValidationViolation]:
    """
    Compare one record's values with the outcome the rules produce for them.

    The per-record step of :func:`check_rule_conformance`, for a caller
    that holds the values rather than a graph: the headless save service
    (:mod:`dynamat.services.specimens`) checks the values a caller
    supplied before it writes anything.

    Parameters
    ----------
    evaluator : RuleEvaluator
        The evaluator that produced *outcome*.
    focus : str
        Label of the record (its URI), carried as the violations'
        focus node.
    values : dict of str to Any
        Full property URI to value, in :func:`record_values` shape.
    outcome : RuleOutcome
        ``evaluator.evaluate(class_uri, values)``; with
        ``recorded_inputs=True`` for a stored record.

    Returns
    -------
    list of ValidationViolation
        One ``"Violation"`` per finding, in the order visibility,
        calculation, population, generation, filter (see the module
        docstring); ``path`` is the field concerned.  Only an outcome
        evaluated with ``recorded_inputs=True`` can give an ``"Info"``.
    """
    return _Checker(evaluator, focus, values, outcome).run()


def _dedupe(results: list[ValidationViolation]) -> list[ValidationViolation]:
    """Keep the first of results equal in focus node, path and message."""
    seen: set[tuple[str, str | None, str]] = set()
    unique: list[ValidationViolation] = []
    for r in results:
        key = (r.focus_node, r.path, r.message)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


# ----------------------------------------------------------------------
# Per-record comparison
# ----------------------------------------------------------------------


class _Checker:
    """Compare one record's stored values with one :class:`RuleOutcome`."""

    def __init__(
        self, evaluator: RuleEvaluator, focus: str, values: dict[str, Any], outcome: RuleOutcome,
    ) -> None:
        self.evaluator = evaluator
        self.focus = focus
        self.values = values
        self.outcome = outcome
        self.results: list[ValidationViolation] = []

    def run(self) -> list[ValidationViolation]:
        self._visibility()
        self._calculations()
        self._populations()
        self._generations()
        self._filters()
        return self.results

    def _add(
        self, rule: Constraint, path: str | None, message: str, value: Any = None,
        severity: str = _VIOLATION,
    ) -> None:
        self.results.append(ValidationViolation(
            severity=severity,
            focus_node=self.focus,
            path=path,
            message=f"{message} [{_rule_label(rule)}]",
            source_shape=rule.uri,
            value=_display(value) if value is not None else None,
        ))

    # -- visibility ------------------------------------------------------

    def _visibility(self) -> None:
        for field_uri, visible in self.outcome.visibility.items():
            if visible or field_uri not in self.values:
                continue
            rule, inverted = self.outcome.visibility_source[field_uri]
            why = ("this rule shows it only when its condition holds, and it does not "
                   "for this record" if inverted else "this rule hides it for this record")
            self._add(
                rule, field_uri,
                f"{_short(field_uri)} is stored, but the form hides it ({why}); "
                f"the form never saves a hidden field",
                self.values[field_uri],
            )

    # -- calculation -----------------------------------------------------

    def _calculations(self) -> None:
        for target, calc in self.outcome.calculations.items():
            if calc.status in ("failed", "unverifiable") or self.outcome.is_hidden(target):
                continue
            stored = self.values.get(target)
            rule = calc.constraint
            if calc.status == "inputs_missing":
                if stored is not None:
                    missing = ", ".join(_short(m) for m in calc.missing_inputs)
                    self._add(
                        rule, target,
                        f"{_short(target)} is stored, but {rule.calculation_function} "
                        f"has no value for {missing}; the form clears a derived value "
                        f"whose inputs are missing",
                        stored,
                    )
                continue
            if calc.status == "not_applicable":
                if stored is not None:
                    self._add(
                        rule, target,
                        f"{_short(target)} is stored, but the condition of no rule "
                        f"deriving it holds for this record; the form clears a derived "
                        f"value no rule computes",
                        stored,
                    )
                continue
            if stored is None:
                self._add(
                    rule, target,
                    f"{_short(target)} is missing, but every input of "
                    f"{rule.calculation_function} is stored; the form would have derived "
                    f"{_quantity(calc.value, calc.unit)}",
                )
                continue
            self._compare_derived(target, calc, stored)

    def _compare_derived(self, target: str, calc: CalculationOutcome, stored: Any) -> None:
        rule = calc.constraint
        number, uncertainty, unit = _numeric_parts(stored)
        if number is None:
            self._add(rule, target,
                      f"{_short(target)} is not a number; {rule.calculation_function} "
                      f"derives {_quantity(calc.value, calc.unit)}", stored)
            return
        if unit and calc.unit and _norm_unit(unit) != _norm_unit(calc.unit):
            converted = self._convert(number, unit, calc.unit)
            if converted is None:
                return          # incompatible unit: the unit shapes report it
            number, uncertainty = converted, uncertainty * abs(self._scale(unit, calc.unit))
        if calc.recorded:
            self._compare_recorded(target, calc, stored, number, uncertainty)
            return
        if not _close(number, calc.value):
            self._add(
                rule, target,
                f"{_short(target)} = {_quantity(number, calc.unit)} does not match "
                f"{rule.calculation_function} of the stored inputs = "
                f"{_quantity(calc.value, calc.unit)}",
                stored,
            )
        if not (_close(uncertainty, round_significant(calc.uncertainty))
                or self._legacy_display_rounding(uncertainty, calc, target)):
            self._add(
                rule, target,
                f"Standard uncertainty of {_short(target)} = "
                f"{_quantity(uncertainty, calc.unit)} does not match the uncertainty "
                f"propagated from the stored inputs = "
                f"{_quantity(calc.uncertainty, calc.unit)} to 6 significant figures "
                f"(an absent uncertainty counts as 0)",
                stored,
            )

    def _compare_recorded(
        self, target: str, calc: CalculationOutcome, stored: Any, number: float, uncertainty: float,
    ) -> None:
        """Note a recorded catalog value the catalog no longer gives (``Info``)."""
        if (_close(number, calc.value)
                and _close(uncertainty, round_significant(calc.uncertainty))):
            return
        self._add(
            calc.constraint, target,
            f"{_short(target)} = {_quantity(number, calc.unit)} +/- {uncertainty:.6g} is the "
            f"catalog value this record was saved with; the catalog now gives "
            f"{_quantity(calc.value, calc.unit)} +/- {calc.uncertainty:.6g} "
            f"({100 * (number / calc.value - 1):+.2f} % stored vs catalog)",
            stored, severity=_INFO,
        )

    def _legacy_display_rounding(
        self, stored: float, calc: CalculationOutcome, target: str,
    ) -> bool:
        """Whether *stored* is the propagated uncertainty as the old spinbox rounded it.

        Legacy branch (see module Notes): until 2026-10-12 the form wrote
        a derived uncertainty through a spinbox fixed at
        :data:`_LEGACY_UNCERTAINTY_DECIMALS` decimals in the unit it
        displayed the result in, which for a power-composed result
        followed the inputs (a diameter typed in ``unit:IN`` showed its
        cross-section in ``unit:IN2``) and was not recorded.  So a
        non-zero stored uncertainty also matches when it equals the
        propagated one rounded to those decimals in one of the units the
        target's widget offers.  A zero (absent) one never matches this
        way.  Kept so the 18 legacy records written that way still pass.
        """
        if stored == 0 or calc.unit is None:
            return False
        for unit in self.evaluator.display_units(self.outcome.class_uri, target):
            scale = self._scale(calc.unit, unit)
            if scale is None or scale == 0:
                continue
            shown = round(calc.uncertainty * scale, _LEGACY_UNCERTAINTY_DECIMALS)
            if shown != 0 and _close(stored, shown / scale):
                return True
        return False

    def _scale(self, from_unit: str, to_unit: str) -> float | None:
        """Factor a difference (an uncertainty) scales by between two units."""
        one, zero = self._convert(1.0, from_unit, to_unit), self._convert(0.0, from_unit, to_unit)
        return None if one is None or zero is None else one - zero

    def _convert(self, value: float, from_unit: str, to_unit: str) -> float | None:
        dq = self.evaluator.ontology_manager.domain_queries
        try:
            return dq.convert_si_to_unit(dq.convert_value_to_si(value, from_unit), to_unit)
        except Exception as exc:  # unknown / incompatible unit: reported by the unit shapes
            logger.debug("No conversion %s -> %s: %s", from_unit, to_unit, exc)
            return None

    # -- population ------------------------------------------------------

    def _populations(self) -> None:
        for field_uri, pop in self.outcome.populations.items():
            if not pop.read_only or self.outcome.is_hidden(field_uri):
                continue
            stored = self.values.get(field_uri)
            if stored is None:
                continue        # stripped (batch-owned) or never saved
            if pop.expected is None:
                self._add(
                    pop.constraint, field_uri,
                    f"{_short(field_uri)} is read-only and copied from {_short(pop.source)}, "
                    f"which has no value for it; the form leaves it empty",
                    stored,
                )
            elif not self._same(stored, pop.expected):
                self._add(
                    pop.constraint, field_uri,
                    f"{_short(field_uri)} is read-only and copied from {_short(pop.source)}, "
                    f"but differs from its value {_display(pop.expected)}",
                    stored,
                )

    def _same(self, stored: Any, expected: Any) -> bool:
        if isinstance(stored, list) or isinstance(expected, list):
            left = stored if isinstance(stored, list) else [stored]
            right = expected if isinstance(expected, list) else [expected]
            return len(left) == len(right) and all(
                any(self._same(a, b) for b in right) for a in left
            )
        if isinstance(stored, dict) or isinstance(expected, dict):
            return self._same_measurement(stored, expected)
        a, b = _as_float(stored), _as_float(expected)
        if a is not None and b is not None:
            return _close(a, b)
        return str(stored).strip().lower() == str(expected).strip().lower()

    def _same_measurement(self, stored: Any, expected: Any) -> bool:
        s_num, _, s_unit = _numeric_parts(stored)
        e_num, _, e_unit = _numeric_parts(expected)
        if s_num is None or e_num is None:
            return stored == expected
        if s_unit and e_unit and _norm_unit(s_unit) != _norm_unit(e_unit):
            s_num = self._convert(s_num, s_unit, e_unit)
            if s_num is None:
                return False
        return _close(s_num, e_num)

    # -- generation ------------------------------------------------------

    def _generations(self) -> None:
        for target, gen in self.outcome.generations.items():
            stored = self.values.get(target)
            if (gen.status != "generated" or gen.pattern is None or stored is None
                    or self.outcome.is_hidden(target)):
                continue
            if not gen.pattern.fullmatch(str(stored)):
                self._add(
                    gen.constraint, target,
                    f"{_short(target)} '{stored}' does not match "
                    f"'{gen.constraint.generation_template}' for material "
                    f"{_short(gen.material or '')}",
                    stored,
                )

    # -- filter ----------------------------------------------------------

    def _filters(self) -> None:
        graph = self.evaluator.ontology_manager.graph
        for rule in self.outcome.filters.values():
            for field_uri in rule.apply_to_fields or ():
                stored = self.values.get(field_uri)
                if stored is None:
                    continue
                for value in stored if isinstance(stored, list) else [stored]:
                    if not isinstance(value, str) or not NamespaceManager.looks_like_uri(value):
                        continue
                    excluded = any(is_instance_of_class(graph, value, c)
                                   for c in rule.exclude_classes or ())
                    included = not rule.filter_by_classes or any(
                        is_instance_of_class(graph, value, c) for c in rule.filter_by_classes
                    )
                    if excluded or not included:
                        self._add(
                            rule, field_uri,
                            f"{_short(value)} is not offered for {_short(field_uri)} on this "
                            f"record (the dropdown is filtered by the form rules)",
                            value,
                        )


# ----------------------------------------------------------------------
# Value helpers
# ----------------------------------------------------------------------


def _close(a: float, b: float) -> bool:
    """Equal within the rounding the form and the serialiser leave behind."""
    return math.isclose(a, b, rel_tol=_REL_TOL, abs_tol=_ABS_TOL)


def _as_float(value: Any) -> float | None:
    """``float(value)`` for numbers and numeric strings, else ``None``."""
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _numeric_parts(value: Any) -> tuple[float | None, float, str | None]:
    """``(number, uncertainty or 0.0, unit)`` of a measurement dict or scalar."""
    if isinstance(value, dict):
        uncertainty = value.get("uncertainty")
        return (
            _as_float(value.get("value")),
            float(uncertainty) if uncertainty else 0.0,
            value.get("unit"),
        )
    return _as_float(value), 0.0, None


def _norm_unit(unit: str) -> str:
    """Full-URI form of a ``unit:`` CURIE, for comparison."""
    return NamespaceManager.normalize_qudt_uri(str(unit))


def _short(uri: str) -> str:
    """Prefixed display form of a platform URI."""
    text = str(uri)
    for base, prefix in (
        ("https://dynamat.utep.edu/ontology#", "dyn:"),
        ("https://dynamat.utep.edu/ontology/gui#", "gui:"),
        ("http://qudt.org/vocab/unit/", "unit:"),
        ("http://qudt.org/vocab/quantitykind/", "qkdv:"),
    ):
        if text.startswith(base):
            return prefix + text[len(base):]
    return text


def _quantity(value: float | None, unit: str | None) -> str:
    """``"31.66922 unit:MilliM2"`` (7 significant figures)."""
    number = "?" if value is None else f"{value:.7g}"
    return f"{number} {_short(unit)}" if unit else number


def _display(value: Any) -> str:
    """Short text of a stored value for ``sh:value``."""
    if isinstance(value, dict):
        if "value" in value:
            text = _quantity(_as_float(value["value"]), value.get("unit"))
            if value.get("uncertainty"):
                text += f" +/- {float(value['uncertainty']):.7g}"
            return text
        return str({k: v for k, v in value.items() if k != "pattern"})
    if isinstance(value, list):
        return ", ".join(_display(v) for v in value)
    return _short(str(value))


def _rule_label(rule: Constraint) -> str:
    """``gui:specimen_c005 "Cylindrical specimen: ..."``."""
    return f'{_short(rule.uri)} "{rule.label}"' if rule.label else _short(rule.uri)
