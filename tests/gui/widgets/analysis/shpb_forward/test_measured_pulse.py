"""The forward solver's measured pulse and the test's response end (2026-12-10).

``ShpbForwardSolverWidget._load_measured_pulse`` reads the processed
incident pulse whole (it is the loading the solver replays) and keeps the
time of the test's ``dyn:hasResponseEndIndex``, when the record has one,
as the end of the measured-mode integration (``_measured_end_s``).  The
method touches only that dict on ``self``, so it is called unbound on a
namespace: no widget, no network.

Ontology Terms
--------------
- ``dyn:AlignmentParams``, ``dyn:hasResponseEndIndex``
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dynamat.config import config

widget_module = pytest.importorskip("dynamat.gui.widgets.analysis.shpb_forward.shpb_forward_widget")

_TEST_ID = "DYNML_TI6AL4VG5_0099_SHPBTest"


def _specimen(root, end):
    spec = root / "DYNML-TI6AL4VG5-0099"
    (spec / "processed").mkdir(parents=True)
    pd.DataFrame({"time_windowed": np.arange(10) * 0.01,               # ms
                  "incident_windowed": np.linspace(0.0, 1e-3, 10)}).to_csv(
        spec / "processed" / f"{_TEST_ID}_processed.csv", index=False)
    if end is not None:
        (spec / f"{_TEST_ID}.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            f"dyn:{_TEST_ID} dyn:hasAlignmentParams [ dyn:hasResponseEndIndex {end} ] .\n",
            encoding="utf-8")


def _load(tmp_path, monkeypatch, end):
    monkeypatch.setattr(config, "SPECIMENS_DIR", tmp_path)
    _specimen(tmp_path, end)
    owner = SimpleNamespace(_measured_end_s={})
    test = SimpleNamespace(specimen_id="DYNML_TI6AL4VG5_0099", test_id=_TEST_ID)
    pulse = widget_module.ShpbForwardSolverWidget._load_measured_pulse(owner, test)
    return pulse, owner._measured_end_s


def test_the_pulse_is_whole_and_the_end_is_its_time(tmp_path, monkeypatch):
    pulse, ends = _load(tmp_path, monkeypatch, 6)
    assert len(pulse.time) == 10                       # the loading is not cut
    assert ends[_TEST_ID] == pytest.approx(6 * 0.01e-3)   # sample 6, in seconds


def test_no_end_no_integration_end(tmp_path, monkeypatch):
    pulse, ends = _load(tmp_path, monkeypatch, None)
    assert len(pulse.time) == 10 and _TEST_ID not in ends
