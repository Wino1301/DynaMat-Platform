"""
Fixtures shared by the rule-executor tests (DependencyManager and RuleEvaluator).

Role
----
Gives both executors of the ``gui:`` form rules the same synthetic rule
set, so the GUI path and the headless path are pinned against one
definition of the behaviour neither shipped rule file can exercise on
its own: two rules whose conditions hold at once deriving one target,
and a calculation whose input another rule hides.

Ontology Terms
--------------
- ``gui:Constraint`` / ``gui:calculationTarget`` / ``gui:hideFields`` --
  the synthetic rules.
- ``dyn:Specimen``, ``dyn:hasSurfaceFinish``, ``dyn:hasFinalLength``,
  ``dyn:hasFinalDiameter``, ``dyn:hasFinalCrossSection`` -- real
  Specimen-form fields the rules use.

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.dependency_manager` and
  :mod:`dynamat.gui.dependencies.rule_evaluator` -- the two executors.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from dynamat.config import Config

# Two rules derive dyn:hasFinalCrossSection while the finish is Polished:
# test_side_area from the final length, test_round_area from the final
# diameter.  test_hide_diameter hides the final diameter for a Lapped
# finish, while test_lapped_area (conditioned on the finish alone, so its
# condition holds) derives the area from that hidden input.  Priorities
# are filled in by the fixture so a test can run the shared-target pair
# in either order.
_SHARED_TARGET_RULES = """
@prefix gui: <https://dynamat.utep.edu/ontology/gui#> .
@prefix dyn: <https://dynamat.utep.edu/ontology#> .

gui:test_side_area a gui:Constraint ;
    gui:forClass dyn:Specimen ;
    gui:triggers (dyn:hasSurfaceFinish dyn:hasFinalLength) ;
    gui:whenValue (dyn:PolishedFinish gui:anyValue) ;
    gui:calculationFunction "square_area" ;
    gui:calculationTarget dyn:hasFinalCrossSection ;
    gui:calculationInputs (dyn:hasFinalLength) ;
    gui:priority {side} .

gui:test_round_area a gui:Constraint ;
    gui:forClass dyn:Specimen ;
    gui:triggers (dyn:hasSurfaceFinish dyn:hasFinalDiameter) ;
    gui:whenValue (dyn:PolishedFinish gui:anyValue) ;
    gui:calculationFunction "circular_area_from_diameter" ;
    gui:calculationTarget dyn:hasFinalCrossSection ;
    gui:calculationInputs (dyn:hasFinalDiameter) ;
    gui:priority {round} .

gui:test_hide_diameter a gui:Constraint ;
    gui:forClass dyn:Specimen ;
    gui:triggers dyn:hasSurfaceFinish ;
    gui:whenValue dyn:LappedFinish ;
    gui:hideFields (dyn:hasFinalDiameter) ;
    gui:priority 70 .

gui:test_lapped_area a gui:Constraint ;
    gui:forClass dyn:Specimen ;
    gui:triggers dyn:hasSurfaceFinish ;
    gui:whenValue dyn:LappedFinish ;
    gui:calculationFunction "circular_area_from_diameter" ;
    gui:calculationTarget dyn:hasFinalCrossSection ;
    gui:calculationInputs (dyn:hasFinalDiameter) ;
    gui:priority 40 .
"""


@pytest.fixture(params=["side-first", "round-first"])
def shared_target_rules_dir(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """A constraints directory: the vocabulary plus the synthetic rules above.

    Parametrised over the pass order of the two shared-target rules
    (descending ``gui:priority``: the higher one runs first).
    """
    side, round_ = (60, 50) if request.param == "side-first" else (50, 60)
    shutil.copy(Config.ONTOLOGY_DIR / "constraints" / "gui_constraint_vocabulary.ttl", tmp_path)
    (tmp_path / "gui_test_rules.ttl").write_text(
        _SHARED_TARGET_RULES.replace("{side}", str(side)).replace("{round}", str(round_)),
        encoding="utf-8",
    )
    return tmp_path
