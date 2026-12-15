"""The tab on the planner's simulated campaign."""

from __future__ import annotations

import pytest
from shpb_planner_fixtures import campaign, choose, planner_catalog  # noqa: F401

import dynamat.config as config_mod


@pytest.fixture
def finish(qtbot):
    """Wait until a task runner has nothing left to do."""
    def wait(runner) -> None:
        qtbot.waitUntil(lambda: not runner.is_busy, timeout=60_000)
    return wait


@pytest.fixture
def tab(campaign, qtbot, finish, monkeypatch, tmp_path):  # noqa: F811
    """The whole activity on the campaign's records, with no calibration runs."""
    from dynamat.gui.widgets.analysis.shot_predictor import ShotPredictorWidget

    om, _, root = campaign
    monkeypatch.setattr(config_mod.config, "specimen_roots", lambda: (root,))
    monkeypatch.setattr(config_mod.config, "ELASTIC_DIR", tmp_path / "elastic")
    monkeypatch.setattr(
        config_mod.config, "calibration_roots", lambda: (tmp_path / "calibrations",))
    widget = ShotPredictorWidget(om)
    qtbot.addWidget(widget)
    choose(widget.plan_page.bar_combo, "PT_IncidentBar")
    choose(widget.material_bar.material_combo, "PT_NoCard")
    finish(widget.runner)
    choose(widget.plan_page.striker_combo, "PT_Striker18")
    finish(widget.runner)
    yield widget
    widget.runner.shutdown()
