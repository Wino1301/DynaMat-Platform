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
- :mod:`dynamat.ontology.input_contract` — the save gate; runs
  :class:`RuleEvaluator` through
  :mod:`dynamat.ontology.rule_conformance`.  The one ontology -> GUI
  import edge, kept Qt-free by this facade being lazy.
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
per-operation ``Counter`` tallies.  Two pure-function helper modules
back the orchestrator: :mod:`widget_values` (widget-type dispatch
for read / write / reset / signal-connect) and
:mod:`condition_evaluator` (the four trigger-pattern matchers plus
the underlying value-comparison primitives).

:class:`RuleEvaluator` is the second executor of the same rules: it
takes one record's values instead of live widgets and computes the
outcome the rules produce (final visibility, derived values with
their propagated uncertainty, populated values, the ID pattern and
the allowed dropdown options).  The save gate
(:class:`dynamat.ontology.input_contract.InputContract`) runs it as a
conformance check, so it imports no Qt.

Every re-export is materialised **lazily** through :pep:`562`
``__getattr__``.  Python runs a package's ``__init__`` before any of
its submodules, so the old eager ``from .dependency_manager import
DependencyManager`` here meant that importing the Qt-free engines
(:mod:`constraint_manager`, :mod:`condition_evaluator`,
:mod:`calculation_engine`, :mod:`generation_engine`,
:mod:`rule_evaluator`) loaded PyQt6 too.  The ontology layer's save
gate imports those engines, and must stay importable without Qt.
Mirrors the lazy facade in :mod:`dynamat.gui`.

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

#: Re-exported symbol -> the submodule that defines it.  Only
#: ``dependency_manager`` imports PyQt6; the rest are Qt-free.
_SYMBOL_MODULES = {
    # Main orchestrator (Qt)
    "DependencyManager": ".dependency_manager",
    # Qt-free record-level executor
    "RuleEvaluator": ".rule_evaluator",
    "RuleOutcome": ".rule_evaluator",
    # Engines
    "CalculationEngine": ".calculation_engine",
    "GenerationEngine": ".generation_engine",
    # Constraint system
    "ConstraintManager": ".constraint_manager",
    "Constraint": ".constraint_manager",
    "TriggerLogic": ".constraint_manager",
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
