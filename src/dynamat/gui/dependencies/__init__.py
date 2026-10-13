"""
Form-field dependency engine — TTL constraints to Qt widget I/O.

Role
----
Owns the runtime constraint pipeline that turns ``gui:Constraint``
TTL declarations into form-widget behaviour: visibility toggling,
derived-value calculation, ID / code generation, individual-driven
field population, and dropdown filtering.  Consumed by
:class:`OntologyFormBuilder` to wire dependencies into every
ontology-driven form the platform builds.

Ontology Terms
--------------
- ``gui:Constraint`` — root class loaded by
  :class:`ConstraintManager` and parsed into :class:`Constraint`
  dataclasses.
- ``gui:triggers`` / ``gui:triggerLogic`` / ``gui:whenValue`` —
  trigger-pattern shape consumed by :func:`evaluate_condition`.
- ``gui:showFields`` / ``gui:hideFields`` — visibility ops.
- ``gui:calculationFunction`` / ``gui:calculationInputs`` /
  ``gui:calculationTarget`` — calculation ops dispatched through
  :class:`CalculationEngine`.
- ``gui:generationTemplate`` / ``gui:generationInputs`` /
  ``gui:generationTarget`` — generation ops dispatched through
  :class:`GenerationEngine`.
- ``gui:populateFields`` / ``gui:targetWidget`` — population ops.
- ``gui:applyToFields`` / ``gui:filterByClass`` /
  ``gui:excludeClass`` — filtering ops on combo-box dropdowns.
- ``dyn:hasUnit`` — read indirectly via
  :meth:`DomainQueries.convert_property_to_si` for SI-aware
  calculations.

Related Modules
---------------
- :mod:`dynamat.ontology.rules` — the Qt-free engines this package
  drives (:class:`ConstraintManager`, :class:`CalculationEngine`,
  :class:`GenerationEngine`, :class:`RuleEvaluator`, the condition
  matcher).  They lived here until 2026-10-13; the old module paths
  (``dynamat.ontology.rules.rule_evaluator`` and siblings) are
  aliases of the canonical modules, and this facade still re-exports
  their public names.
- :mod:`dynamat.gui.builders.ontology_form_builder` — primary
  consumer; constructs a :class:`DependencyManager` after building
  each form and delegates field wiring.
- :mod:`dynamat.ontology.query.domain_queries` — backs the
  ``ontology_manager.domain_queries.*`` unit-resolution façade used
  by :meth:`DependencyManager._convert_to_si`.
- :mod:`dynamat.ontology.core` — :class:`NamespaceManager` for URI
  resolution and local-name extraction throughout the engine.

Notes
-----
Pipeline shape::

    TTL Constraint Files
           |
           v
    +-------------------+
    | ConstraintManager |  (loads & parses TTL constraints)
    +-------------------+
           |
           v
    +-------------------+     +-------------------+     +-------------------+
    | DependencyManager | --> | CalculationEngine | --> | GenerationEngine  |
    |  (orchestration)  |     |  (math functions) |     |  (ID generation)  |
    +-------------------+     +-------------------+     +-------------------+

The orchestrator (:class:`DependencyManager`) holds no Qt-signal
broadcast channel — failures surface through three live channels:
``self.logger.error`` with full traceback, the bounded
``_recent_errors`` buffer (last 10, accessible via
``get_statistics()['errors']``), and the per-constraint /
per-operation ``Counter`` tallies.  :mod:`widget_values` (widget-type
dispatch for read / write / reset / signal-connect) backs it here;
the condition matcher and the engines live in
:mod:`dynamat.ontology.rules`.

:class:`RuleEvaluator` (in :mod:`dynamat.ontology.rules`) is the
second executor of the same rules: it takes one record's values
instead of live widgets and computes the outcome the rules produce.
The save gate and the headless save service
(:mod:`dynamat.services.specimens`) run it.

Every re-export is materialised **lazily** through :pep:`562`
``__getattr__``, so ``from dynamat.gui.dependencies import
ConstraintManager`` loads no Qt; only :class:`DependencyManager` (and
:mod:`widget_values`) import PyQt6.  Mirrors the lazy facade in
:mod:`dynamat.gui`.

Examples
--------
>>> from dynamat.gui.dependencies import DependencyManager
>>> dep_manager = DependencyManager(ontology_manager, constraint_dir)
>>> # Constraints fire automatically when form fields change; errors
>>> # land in dep_manager.get_statistics()['errors'].
>>> dep_manager.setup_dependencies(form_widget, "dyn:Specimen")
"""

from __future__ import annotations

import importlib
from typing import Any

#: Re-exported symbol -> the module that defines it.  Only
#: ``dependency_manager`` imports PyQt6; the engines are the Qt-free
#: :mod:`dynamat.ontology.rules` modules.
_SYMBOL_MODULES = {
    # Main orchestrator (Qt)
    "DependencyManager": ".dependency_manager",
    # Qt-free record-level executor
    "RuleEvaluator": "dynamat.ontology.rules.rule_evaluator",
    "RuleOutcome": "dynamat.ontology.rules.rule_evaluator",
    # Engines
    "CalculationEngine": "dynamat.ontology.rules.calculation_engine",
    "GenerationEngine": "dynamat.ontology.rules.generation_engine",
    # Constraint system
    "ConstraintManager": "dynamat.ontology.rules.constraint_manager",
    "Constraint": "dynamat.ontology.rules.constraint_manager",
    "TriggerLogic": "dynamat.ontology.rules.constraint_manager",
}


def __getattr__(name: str) -> Any:
    """Import the submodule that defines *name* on first access."""
    if name in _SYMBOL_MODULES:
        value = getattr(importlib.import_module(_SYMBOL_MODULES[name], __name__), name)
        globals()[name] = value          # cache: __getattr__ runs once per name
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    # Main orchestrator
    "DependencyManager",
    # Qt-free record-level executor
    "RuleEvaluator",
    "RuleOutcome",
    # Engines
    "CalculationEngine",
    "GenerationEngine",
    # Constraint system
    "ConstraintManager",
    "Constraint",
    "TriggerLogic",
]
