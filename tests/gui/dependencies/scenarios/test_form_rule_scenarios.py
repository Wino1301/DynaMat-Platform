"""
Integration test: form_rule_scenarios (Qt / headless parity baseline).

Pins the outcome of every shipped ``gui:Constraint`` form rule by
replaying user actions on real forms and checking the settled state.
The same scenarios run against the Qt-free rule evaluator (the save
gate's executor) through the ``driver`` fixture (see ``conftest.py``),
so any divergence between the two paths fails here.

Workflow steps (per scenario, per driver):
  1. Build the scenario's form class through ``OntologyFormBuilder`` (its
     ``DependencyManager`` loads ``ontology/constraints/gui_*_rules.ttl``),
     or, headless, start an empty record for ``RuleEvaluator``.
  2. Replay the user actions (set / clear / load) in order; cascades run
     through Qt signal re-entry (headless: one evaluator pass per action).
  3. Read back visibility, values (unit, uncertainty, source), read-only
     state, dropdown options and property-display text for every
     rule-governed field.
  4. Compare with the scenario's expectation; for scenarios declaring
     ``reorderings``, replay each alternative order and require the
     identical outcome.

Ontology Terms
--------------
- ``gui:Constraint`` -- every shipped rule (57 since 2026-11-20:
  ``gui:specimen_batch_c004`` removed and ``gui:design_c006`` added
  2026-10-09, the dead ``gui:export_c001`` removed 2026-10-13,
  ``gui:shpb_c003`` added 2026-11-20); the coverage guard
  enumerates them from a real ``ConstraintManager``.
- ``gui:showFields`` / ``gui:hideFields`` / ``gui:calculationTarget`` /
  ``gui:generationTarget`` / ``gui:populateFields`` /
  ``gui:applyToFields`` / ``gui:targetWidget`` -- the operations pinned.

Related Modules
---------------
- :mod:`dynamat.gui.builders.ontology_form_builder`,
  :mod:`dynamat.gui.dependencies.dependency_manager`,
  :mod:`dynamat.gui.dependencies.condition_evaluator`,
  :mod:`dynamat.gui.dependencies.calculation_engine`,
  :mod:`dynamat.gui.dependencies.generation_engine` -- the Qt path.
- :mod:`dynamat.gui.dependencies.rule_evaluator` -- the headless path.
- ``rule_scenarios`` / ``rule_scenario_spec`` / ``rule_scenario_qt_driver``
  / ``rule_scenario_headless_driver`` -- data, contract and drivers (this
  directory).

Fixtures used:
  - ``driver`` (scenarios conftest) -- one fresh driver per test per registered driver.
  - ``scenario_ontology_manager`` (scenarios conftest) -- isolated ontology
    + synthetic catalog; the real user data tree is never read.

Validates that:
- Every rule's outcome on its form matches the pinned expectation.
- Every rule is covered by a scenario or explicitly allow-listed.
- Orders the GUI claims are equivalent really reach the same state.
"""

from __future__ import annotations

from typing import Any

import pytest
from rdflib import RDFS, URIRef

from dynamat.gui.dependencies.constraint_manager import ConstraintManager

from rule_scenario_spec import Outcome, Scenario, expand, mismatches
from rule_scenarios import SCENARIOS, UNREACHABLE_RULES


def _params(scenarios: list[Scenario]) -> list[Any]:
    params = []
    for s in scenarios:
        marks = [pytest.mark.xfail(strict=True, reason=s["xfail"])] if "xfail" in s else []
        params.append(pytest.param(s, id=s["id"], marks=marks))
    return params


def _skip_if_unmodelled(driver: Any, scenario: Scenario) -> None:
    reason = getattr(driver, "skips", {}).get(scenario["id"])
    if reason:
        pytest.skip(f"{driver.name}: {reason}")


def _check(scenario: Scenario, outcome: Outcome, driver: Any) -> None:
    """Compare what *driver* models of the expectation (see rule_scenario_spec Notes)."""
    assert outcome["errors"] == [], f"rule evaluation errors: {outcome['errors']}"
    unsupported = getattr(driver, "unsupported", frozenset())
    expected = {k: v for k, v in scenario["expected"].items() if k not in unsupported}
    problems = mismatches(expected, outcome, getattr(driver, "express", None))
    assert not problems, f"{scenario['id']} [{driver.name}]:\n  " + "\n  ".join(problems)


# ============================================================================
# Pinned outcomes
# ============================================================================

@pytest.mark.parametrize("scenario", _params(SCENARIOS))
def test_scenario(driver: Any, scenario: Scenario) -> None:
    """The settled form state after the scenario's actions is the pinned one."""
    _skip_if_unmodelled(driver, scenario)
    _check(scenario, driver.apply(scenario["form"], scenario["actions"]), driver)


_REORDERED = [
    pytest.param(s, order, id=f"{s['id']}-{''.join(map(str, order))}")
    for s in SCENARIOS
    for order in s.get("reorderings", [])
]


@pytest.mark.parametrize(("scenario", "order"), _REORDERED)
def test_reordered_actions_reach_the_same_outcome(
    driver: Any, scenario: Scenario, order: list[int],
) -> None:
    """An equivalent action order yields the identical outcome, not just a passing one."""
    assert sorted(order) == list(range(len(scenario["actions"]))), "not a permutation"
    _skip_if_unmodelled(driver, scenario)
    canonical = driver.apply(scenario["form"], scenario["actions"])
    reordered = driver.apply(scenario["form"], [scenario["actions"][i] for i in order])
    _check(scenario, reordered, driver)
    for key in canonical:
        assert reordered[key] == canonical[key], f"{key} differs between orders"


# ============================================================================
# Coverage guard
# ============================================================================

@pytest.fixture(scope="module")
def shipped_rules() -> dict[str, Any]:
    """Every gui:Constraint loaded from the real constraints directory."""
    return dict(ConstraintManager().constraints_by_uri)


def test_every_rule_has_a_scenario_or_an_allow_list_reason(shipped_rules: dict[str, Any]) -> None:
    """A new gui: rule without a scenario (or allow-list reason) fails here."""
    covered = {expand(r) for s in SCENARIOS for r in s["covers"]}
    allowed = {expand(r) for r in UNREACHABLE_RULES}
    missing = sorted(set(shipped_rules) - covered - allowed)
    assert not missing, f"rules with no scenario: {missing}"
    assert not covered & allowed, f"allow-listed rules also covered: {sorted(covered & allowed)}"


def test_scenarios_name_only_shipped_rules(shipped_rules: dict[str, Any]) -> None:
    """``covers`` / allow-list entries are real rule URIs (catches typos and removals)."""
    named = {expand(r) for s in SCENARIOS for r in s["covers"]} | {
        expand(r) for r in UNREACHABLE_RULES
    }
    assert not named - set(shipped_rules), sorted(named - set(shipped_rules))


def test_covered_rules_apply_to_the_scenario_form(
    shipped_rules: dict[str, Any], scenario_ontology_manager: Any,
) -> None:
    """Each covered rule's gui:forClass is the scenario form or one of its ancestors."""
    graph = scenario_ontology_manager.graph
    wrong = []
    for s in SCENARIOS:
        ancestors = {str(c) for c in graph.transitive_objects(URIRef(expand(s["form"])), RDFS.subClassOf)}
        for rule in s["covers"]:
            if shipped_rules[expand(rule)].for_class not in ancestors:
                wrong.append(f"{s['id']}: {rule}")
    assert not wrong, wrong


def test_scenario_ontology_holds_only_the_synthetic_catalog(
    scenario_ontology_manager: Any,
) -> None:
    """The isolated tree, not the real user data tree, supplied the individuals."""
    materials = scenario_ontology_manager.domain_queries.get_instances_of_class(
        expand("dyn:Material"), include_subclasses=True,
    )
    assert {m["uri"] for m in materials} == {expand("dyn:ScnAlloy"), expand("dyn:ScnComposite")}


def test_scenario_ids_are_unique() -> None:
    """Scenario ids double as pytest ids; duplicates would hide a scenario."""
    ids = [s["id"] for s in SCENARIOS]
    assert len(ids) == len(set(ids)), sorted({i for i in ids if ids.count(i) > 1})


@pytest.mark.parametrize("rule", sorted(UNREACHABLE_RULES))
def test_unreachable_rules_stay_unreachable(
    driver: Any, shipped_rules: dict[str, Any], rule: str,
) -> None:
    """An allow-listed rule's triggers are absent from its form.

    When the trigger property returns to the ontology this fails, and the
    allow-list entry must become a real scenario.
    """
    constraint = shipped_rules[expand(rule)]
    outcome = driver.apply(constraint.for_class, [])
    assert set(constraint.triggers) <= outcome["absent"], (
        f"{rule} trigger now on the {constraint.for_class} form; write a scenario for it"
    )
