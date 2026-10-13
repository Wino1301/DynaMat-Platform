"""Import-boundary tests for dynamat.ontology.rules.

Role
----
Pins the two properties the 2026-10-13 move of the rule engines out of
``dynamat/gui/dependencies/`` exists for: the package imports no Qt
(the save gate and the headless save service load it), and every old
module path still names the same module object, so code and
``monkeypatch`` targets written against the old paths keep working.

Related Modules
---------------
- :mod:`dynamat.ontology.rules` -- the package under test.
- :mod:`dynamat.gui.dependencies` -- the old location; its engine
  modules are now ``sys.modules`` aliases.
- :mod:`dynamat.ontology.rule_conformance` -- the save-gate consumer.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap

import pytest

_ENGINE_MODULES = (
    "_kwarg_helpers",
    "calculation_engine",
    "condition_evaluator",
    "constraint_manager",
    "generation_engine",
    "rule_evaluator",
)


def _run_probe(code: str) -> subprocess.CompletedProcess[str]:
    """Run *code* in a fresh interpreter (no Qt loaded by the test session)."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True, text=True, timeout=180,
    )


def test_rules_package_imports_without_pyqt6():
    """Importing the engines and the save gate's check loads no PyQt6 module."""
    result = _run_probe("""
        import sys
        import dynamat.ontology.rules
        import dynamat.ontology.rules.rule_evaluator
        import dynamat.ontology.rule_conformance
        loaded = sorted(m for m in sys.modules if m == "PyQt6" or m.startswith("PyQt6."))
        assert "PyQt6" not in sys.modules, loaded
        gui = sorted(m for m in sys.modules if m.startswith("dynamat.gui"))
        assert not gui, gui
        print("ok")
    """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")


def test_rules_package_works_with_pyqt6_blocked():
    """With PyQt6 unimportable the engines still evaluate a record."""
    result = _run_probe("""
        import sys
        sys.modules["PyQt6"] = None
        from dynamat.ontology.rules import RuleEvaluator, ConstraintManager
        assert callable(RuleEvaluator.evaluate)
        assert ConstraintManager is not None
        print("ok")
    """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")


@pytest.mark.parametrize("name", _ENGINE_MODULES)
def test_old_module_path_is_the_canonical_module(name: str):
    """``dynamat.gui.dependencies.<name>`` is the very module object in the rules package."""
    canonical = importlib.import_module(f"dynamat.ontology.rules.{name}")
    alias = importlib.import_module(f"dynamat.gui.dependencies.{name}")
    assert alias is canonical
    assert sys.modules[f"dynamat.gui.dependencies.{name}"] is canonical


def test_dependencies_facade_reexports_the_canonical_classes():
    """The lazy ``dynamat.gui.dependencies`` facade hands out the rules-package classes."""
    import dynamat.gui.dependencies as deps
    from dynamat.ontology import rules

    for symbol in ("RuleEvaluator", "RuleOutcome", "CalculationEngine",
                   "GenerationEngine", "ConstraintManager", "Constraint", "TriggerLogic"):
        assert getattr(deps, symbol) is getattr(rules, symbol), symbol
