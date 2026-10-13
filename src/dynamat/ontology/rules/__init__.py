"""
Qt-free executors of the ``gui:`` form rules.

Role
----
Parses the ``gui:Constraint`` rules in ``ontology/constraints/`` and
runs them without widgets: :class:`ConstraintManager` loads the rule
files into :class:`Constraint` records, :mod:`condition_evaluator`
decides a rule's trigger condition, :class:`CalculationEngine` runs the
named formulas and their uncertainty propagation,
:class:`GenerationEngine` renders ID templates, and
:class:`RuleEvaluator` replays the form's full rule pass over one
record's values and reports the outcome (:class:`RuleOutcome`).

Three consumers share these engines, so the rules have one
implementation:

- the Qt form (:class:`dynamat.gui.dependencies.DependencyManager`),
  which runs them against live widgets;
- the save gate (:class:`dynamat.ontology.input_contract.InputContract`,
  through :mod:`dynamat.ontology.rule_conformance`), which compares
  every saved record with :meth:`RuleEvaluator.evaluate`'s outcome;
- the headless save service (:mod:`dynamat.services.specimens`), which
  derives calculated, populated and generated fields with
  :class:`RuleEvaluator` instead of trusting the caller.

Nothing in this package imports PyQt6; ``tests/ontology/rules/
test_rules_package.py`` pins that in a subprocess.

Ontology Terms
--------------
- ``gui:Constraint`` -- every rule, parsed by :class:`ConstraintManager`
- ``gui:triggers`` / ``gui:whenValue`` / ``gui:triggerLogic`` -- the
  condition :func:`condition_evaluator.evaluate_condition` decides
- ``gui:calculationFunction`` -- a :class:`CalculationEngine` formula
- ``gui:generationTemplate`` -- a :class:`GenerationEngine` template
- ``gui:populateFields`` / ``gui:showFields`` / ``gui:hideFields`` /
  ``gui:applyToFields`` -- the other ops :class:`RuleEvaluator` replays

Related Modules
---------------
- :mod:`dynamat.gui.dependencies` -- the Qt executor; its old engine
  paths (``dynamat.gui.dependencies.rule_evaluator`` and siblings) are
  aliases of the modules here
- :mod:`dynamat.ontology.rule_conformance` -- turns a
  :class:`RuleOutcome` into save-gate violations
- :mod:`dynamat.ontology.constraints` -- the rule TTL files

Notes
-----
The engines moved here from ``dynamat/gui/dependencies/`` on
2026-10-13 (history follows with ``git log --follow``).  Before, the
ontology layer's save gate imported them from the GUI package, kept
Qt-free only by that package's lazy facade.
"""

from __future__ import annotations

from .calculation_engine import CalculationEngine
from .constraint_manager import Constraint, ConstraintManager, TriggerLogic
from .generation_engine import GenerationEngine
from .rule_evaluator import (
    CalculationOutcome,
    GenerationOutcome,
    PopulationOutcome,
    RuleEvaluator,
    RuleOutcome,
    record_values,
)

__all__ = [
    "CalculationEngine",
    "CalculationOutcome",
    "Constraint",
    "ConstraintManager",
    "GenerationEngine",
    "GenerationOutcome",
    "PopulationOutcome",
    "RuleEvaluator",
    "RuleOutcome",
    "TriggerLogic",
    "record_values",
]
