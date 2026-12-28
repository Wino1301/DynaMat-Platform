"""Tests for the bounds-derivation wizard's fit page and its Revise seed.

The page runs on a duck-typed dataset and a recording plot; the worker is
replaced, the numerics have their own tests
(``tests/models/calibration/bounds/test_engine_writer.py``).

Validates that:
- the overlay draws observed and fitted curves only where the fit read
  them, a point gated out inside the window included, and skips a test
  with no points in its window;
- a fit belongs to the dataset it ran on, the one loaded when Run was
  clicked: after a new load it blocks Next, and re-entering the page does
  not draw it over the new data;
- Revise restores every window setting of the card's record;
- the card a derivation starts from (a revised card, the newest folder
  card, a material's catalog card; not a class fallback) is kept with
  the checksum of its values as read, and the export page hands both to
  the writer.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from dynamat.gui.widgets.analysis.bounds_derivation.derivation_wizard import (
    BoundsDerivationWizard,
)
from dynamat.gui.widgets.analysis.bounds_derivation.pages import unbounded_fit_page
from dynamat.gui.widgets.analysis.bounds_derivation.pages.unbounded_fit_page import (
    UnboundedFitPage,
)
from dynamat.gui.widgets.analysis.bounds_derivation.state import BoundsState
from dynamat.models.calibration.bounds import UnboundedFitResult
from dynamat.models.constitutive import JOHNSON_COOK

_N = 100


def _test(test_id, w_point):
    return SimpleNamespace(
        test_id=test_id, strain=np.linspace(0.0, 0.5, _N), stress=np.full(_N, 1400.0),
        strain_rate=np.full(_N, 1000.0), T_star=np.zeros(_N),
        w_point=w_point, assessment_mask=w_point > 0,
    )


def _dataset():
    window = np.zeros(_N)
    window[10:40] = 1.0
    window[20] = 0.0  # gated out inside the window
    return SimpleNamespace(
        tests=[_test("T1", window), _test("T_empty", np.zeros(_N))],
        edot_ref=1000.0, T_room=293.0, melting_point=1900.0,
    )


@pytest.fixture
def page(qtbot, ontology_manager):
    state = BoundsState()
    state.dataset = _dataset()
    p = UnboundedFitPage(state, ontology_manager)
    qtbot.addWidget(p)
    p._setup_ui()
    p._initialized = p._defaults_loaded = True
    p._plot = MagicMock()
    return p


def _fit(page, dataset):
    """Finish a fit that ran on *dataset*."""
    page.state.fit_model = JOHNSON_COOK
    result = UnboundedFitResult(
        params={"A": 1100.0, "B": 500.0, "n": 0.2, "C": 0.01, "m": 1.0},
        sigma={"A": 1.0, "B": 1.0, "n": 0.01, "C": 0.001, "m": 0.0},
        rms_residual=50.0, n_tests=2, n_effective=29,
        fixed_params={}, model_key="johnson_cook",
    )
    page._on_fit_ok(result, {"A": 20.0, "B": 30.0, "n": 0.02, "C": 0.002, "m": 0.1}, dataset)


class TestOverlay:

    def test_only_the_points_the_fit_read(self, page):
        _fit(page, page.state.dataset)
        calls = page._plot.add_trace.call_args_list
        assert len(calls) == 2  # T1 observed + fitted; T_empty has nothing to show
        inside = page.state.dataset.tests[0].w_point > 0
        for call in calls:
            np.testing.assert_array_equal(np.isfinite(call.args[0]), inside)


class TestStaleFit:

    def test_current_fit_advances(self, page):
        _fit(page, page.state.dataset)
        assert page.validatePage() is True

    def test_a_new_load_blocks_next(self, page, monkeypatch):
        warnings: list = []
        monkeypatch.setattr(page, "show_warning", lambda title, msg: warnings.append(title))
        _fit(page, page.state.dataset)
        page.state.dataset = _dataset()
        assert page.validatePage() is False
        assert warnings == ["Stale Fit"]

    def test_re_entry_does_not_draw_it_over_the_new_data(self, page, monkeypatch):
        said: list = []
        monkeypatch.setattr(page, "set_status", lambda msg, is_error=False: said.append(msg))
        _fit(page, page.state.dataset)
        page._plot.reset_mock()
        page.state.dataset = _dataset()
        page.initializePage()
        page._plot.clear.assert_not_called()
        assert "run the fit again" in said[-1]

    def test_a_load_during_the_fit_makes_it_stale(self, page, monkeypatch):
        worker = MagicMock()
        monkeypatch.setattr(unbounded_fit_page, "BoundsFitWorker", lambda *a, **k: worker)
        monkeypatch.setattr(page, "_resolve_model", lambda: JOHNSON_COOK)
        ran_on = page.state.dataset
        page._on_run()
        page.state.dataset = _dataset()
        done = worker.finished_ok.connect.call_args.args[0]
        done(UnboundedFitResult(params={}, sigma={}, model_key="johnson_cook"), {})
        assert page.state.fit_dataset is ran_on
        assert page.state.fit_is_stale()


class TestReviseSeed:

    def test_every_window_setting_comes_back(self, tmp_path):
        window = {"stress_drop_fraction": 0.9, "min_stress_threshold": 100.0,
                  "min_strain_threshold": 0.03, "equilibrium_gated_start": True}
        (tmp_path / "X_derivation_card.json").write_text(json.dumps({"window_settings": window}))
        wizard = SimpleNamespace(state=BoundsState())
        card = SimpleNamespace(model_family="johnson_cook", card_uri="http://x#Card",
                               folder=tmp_path, edot_ref=None, surface_tstar_ref=None,
                               value_digest="ab" * 32)
        BoundsDerivationWizard._seed_from_card(wizard, card)
        request = wizard.state.dataset_request()
        assert {key: request[key] for key in window} == window
        # The revised card is the predecessor, with the checksum of its values as read.
        assert (wizard.state.predecessor_uri, wizard.state.predecessor_digest) == (
            card.card_uri, "ab" * 32)


class TestPredecessorValues:
    """The card a derivation starts from goes to the writer with the checksum of its values.

    The checksum comes with the corridors carried over: the folder card
    summary's or the resolved ``ParameterBounds``' ``value_digest``, both
    computed from the graph those corridors were read from.
    """

    MATERIAL = "https://dynamat.utep.edu/ontology#SS316"
    CORRIDORS = {"A": (500.0, 700.0), "B": (1000.0, 2000.0), "n": (0.5, 0.9),
                 "C": (0.01, 0.1), "m": (0.8, 1.2)}

    def _resolve(self, page, monkeypatch, *, folder_card=None, bounds=None) -> BoundsState:
        page.state.material_uri, page.state.material_name = self.MATERIAL, "SS316"
        monkeypatch.setattr(page, "_resolve_model", lambda: JOHNSON_COOK)
        monkeypatch.setattr("dynamat.ontology.query.bounds_card_index.resolve_active_card",
                            lambda *_a: folder_card)
        loader = SimpleNamespace(_resolve_bounds=lambda *_a: bounds,
                                 _extract_reference_strain_rate=lambda _uri: 1000.0)
        monkeypatch.setattr("dynamat.ontology.query.CalibrationExperimentLoader",
                            lambda _om: loader)
        page._resolve_predecessor()
        return page.state

    def test_a_folder_card(self, page, monkeypatch, tmp_path):
        card = SimpleNamespace(
            card_uri="https://dynamat.utep.edu/ontology#SS316_JCBounds_001", folder=tmp_path,
            bounds={"hasJCYieldStrength": (500.0, 700.0)}, edot_ref=1000.0,
            surface_tstar_ref=None, value_digest="ab" * 32)
        state = self._resolve(page, monkeypatch, folder_card=card)
        assert (state.predecessor_uri, state.predecessor_digest) == (card.card_uri, "ab" * 32)

    def test_a_material_card_of_the_catalog(self, page, monkeypatch):
        from dynamat.models.constitutive import ParameterBounds

        bounds = ParameterBounds(self.CORRIDORS, "https://dynamat.utep.edu/ontology#SS316_JCBounds",
                                 level=2, value_digest="cd" * 32)
        state = self._resolve(page, monkeypatch, bounds=bounds)
        assert (state.predecessor_uri, state.predecessor_digest, state.predecessor_folder) == (
            bounds.source_uri, "cd" * 32, None)

    def test_a_class_fallback_is_no_predecessor(self, page, monkeypatch):
        from dynamat.models.constitutive import ParameterBounds

        page.state.predecessor_uri, page.state.predecessor_digest = "http://x#Old", "ef" * 32
        bounds = ParameterBounds(self.CORRIDORS, "https://dynamat.utep.edu/ontology#MetalJCBounds",
                                 level=1, value_digest="01" * 32)
        state = self._resolve(page, monkeypatch, bounds=bounds)
        assert state.predecessor_uri is None and state.predecessor_digest is None

    def test_the_export_page_hands_it_to_the_writer(self, monkeypatch, tmp_path):
        from dynamat.gui.widgets.analysis.bounds_derivation.pages import export_page
        from dynamat.models.calibration.bounds import writer

        calls = []
        monkeypatch.setattr(writer, "write_bounds_derivation",
                            lambda *_a, **kw: calls.append(kw) or tmp_path)
        state = BoundsState()
        state.fit_model, state.fit_result, state.corridors = JOHNSON_COOK, object(), self.CORRIDORS
        state.predecessor_uri, state.predecessor_digest = "http://x#Card", "cd" * 32
        button = SimpleNamespace(setEnabled=lambda _on: None, isChecked=lambda: False)
        stub = SimpleNamespace(
            state=state, get_current_user=lambda: "dyn:User_Test",
            _resolve_destination=lambda: (tmp_path, "SS316"), _write_btn=button,
            _supersede_box=button, _refresh_summary=lambda: None,
            set_status=lambda *_a, **_k: None, show_warning=lambda *_a: None,
            _push_to_hub=lambda *_a: None)
        export_page.BoundsExportPage._on_write.__wrapped__(stub)
        [kw] = calls
        assert (kw["predecessor_uri"], kw["predecessor_digest"]) == ("http://x#Card", "cd" * 32)
