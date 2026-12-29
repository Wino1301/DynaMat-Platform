"""Tests for the bounds card's derivation span against a calibration's tests.

``bounds_card_of`` finds the folder card a dataset's bounds came from,
``bounds_span_warnings`` compares its derivation span with the tests now
selected by the shared tolerance, and ``TestSelection`` carries the
wizard's selection to the Bounds Derivation Tool.  The derivation side
(``BoundsDerivationWizard``'s ``selection``, ``derive_on``,
``MainWindow.open_bounds_derivation``) is pinned here too.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dynamat.gui.widgets.analysis.bounds_derivation.state import BoundsState
from dynamat.gui.widgets.analysis.strength_model_calibration.state import bounds_span as BS
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)
from dynamat.ontology.query import bounds_card_index

_DYN = "https://dynamat.utep.edu/ontology#"
#: The SS316 JC bounds card's derivation span (2026-12-27).
_SPAN = {"strain": (0.002000946, 0.4096731), "strain_rate": (964.67, 4743.475),
         "tstar": (6.368e-05, 0.0799448)}


def _dataset(rate=(964.67, 4743.475), source=f"{_DYN}JCBOUNDS_SS316_001_Card"):
    return SimpleNamespace(
        material_uri=f"{_DYN}SS316", material_name="SS316",
        jc_bounds=SimpleNamespace(source_uri=source),
        suggested_input_domain=lambda: {"eps": (0.002, 0.40), "rate": rate,
                                        "tstar": (1e-4, 0.08)})


def _card(uri=f"{_DYN}JCBOUNDS_SS316_001_Card", ranges=_SPAN):
    return SimpleNamespace(card_uri=uri, derivation_ranges=dict(ranges))


class TestBoundsCardOf:

    def test_found_by_its_uri(self, monkeypatch, tmp_path):
        seen = []

        def listed(roots, slug, material_uri, family=None):
            seen.append(slug)
            return [_card(f"{_DYN}Other"), _card()]

        monkeypatch.setattr(bounds_card_index, "list_bounds_cards", listed)
        card = BS.bounds_card_of(_dataset(), roots=[tmp_path])
        assert card.card_uri.endswith("JCBOUNDS_SS316_001_Card")
        assert seen == ["SS316"]  # display name and local name share the slug

    def test_a_graph_card_or_none_is_not_found(self, monkeypatch, tmp_path):
        monkeypatch.setattr(bounds_card_index, "list_bounds_cards", lambda *a, **k: [])
        assert BS.bounds_card_of(_dataset(), roots=[tmp_path]) is None
        assert BS.bounds_card_of(_dataset(source=""), roots=[tmp_path]) is None


class TestBoundsSpanWarnings:

    def test_the_cards_own_tests_are_quiet(self):
        assert BS.bounds_span_warnings(_dataset(), _card()) == []

    def test_a_test_near_the_edge_is_quiet(self):
        # 900 /s is inside the margin (10 % of the span in log10: about 823 /s).
        assert BS.bounds_span_warnings(_dataset(rate=(900.0, 4743.475)), _card()) == []

    def test_leaving_tests_out_is_quiet(self):
        assert BS.bounds_span_warnings(_dataset(rate=(1500.0, 3000.0)), _card()) == []

    def test_a_gentle_test_warns(self):
        (warning,) = BS.bounds_span_warnings(_dataset(rate=(448.0, 4743.475)), _card())
        assert str(warning) == (
            "The tests' strain rate reaches 448 /s, below the 964.7-4743 /s the "
            "bounds card was derived over.")

    def test_a_card_without_a_span_is_not_checked(self):
        assert BS.bounds_span_warnings(_dataset(rate=(448.0, 4743.0)), _card(ranges={})) == []


class TestTestSelection:

    def _state(self):
        state = CalibrationState()
        state.material_uri, state.material_name = f"{_DYN}SS316", "SS316"
        state.model_family = "zerilli_armstrong"
        state.batch_uris = [f"{_DYN}Batch_A"]
        state.excluded_test_uris = [f"{_DYN}T1"]
        state.quality_measurement_criteria = {"x": (0.0, 1.0)}
        state.calibration_config_form_data = {f"{_DYN}hasStressDropFraction": 0.8}
        return state

    def test_carries_the_selection_to_a_derivation(self):
        source = self._state()
        target = BoundsState()
        BS.TestSelection.of(source).apply_to(target)
        for name in BS._FIELDS:
            assert getattr(target, name) == getattr(source, name)

    def test_held_out_tests_are_left_out_of_the_derivation(self):
        """A card fitted to them would carry them into training (H34)."""
        source = self._state()
        source.validation_test_uris = [f"{_DYN}T9", f"{_DYN}T1"]
        target = BoundsState()
        BS.TestSelection.of(source).apply_to(target)
        assert target.excluded_test_uris == [f"{_DYN}T1", f"{_DYN}T9"]
        assert source.excluded_test_uris == [f"{_DYN}T1"]

    def test_the_two_wizards_do_not_share_it(self):
        source = self._state()
        target = BoundsState()
        BS.TestSelection.of(source).apply_to(target)
        target.excluded_test_uris.append(f"{_DYN}T2")
        assert source.excluded_test_uris == [f"{_DYN}T1"]


class TestDerivationOnTheSelection:

    def test_the_selection_wins_over_the_cards_record(self, qtbot, ontology_manager, tmp_path):
        from dynamat.gui.widgets.analysis.bounds_derivation.derivation_wizard import (
            BoundsDerivationWizard,
        )

        selection = BS.TestSelection(
            material_uri=f"{_DYN}SS316", material_name="SS316", model_family="johnson_cook",
            batch_uris=[f"{_DYN}Batch_A"], excluded_test_uris=[f"{_DYN}T1"])
        card = SimpleNamespace(
            model_family="johnson_cook", card_uri=f"{_DYN}JCBOUNDS_SS316_001_Card",
            folder=tmp_path, edot_ref=1700.0, surface_tstar_ref=0.02, value_digest="ab" * 32)
        wizard = BoundsDerivationWizard(
            ontology_manager, selection.material_uri, selection.material_name,
            revise_card=card, selection=selection)
        qtbot.addWidget(wizard)
        state = wizard.state
        assert state.predecessor_uri == card.card_uri and state.bounds_edot_ref == 1700.0
        assert state.batch_uris == [f"{_DYN}Batch_A"]
        assert state.excluded_test_uris == [f"{_DYN}T1"]

    def test_derive_on_opens_a_wizard_on_the_selection(self):
        from dynamat.gui.widgets.analysis.bounds_derivation import BoundsDerivationWidget

        widget = BoundsDerivationWidget.__new__(BoundsDerivationWidget)
        widget._wizard = None
        widget._open_wizard = MagicMock()
        selection = BS.TestSelection(f"{_DYN}SS316", "SS316", "johnson_cook")
        BoundsDerivationWidget.derive_on(widget, selection, "card")
        widget._open_wizard.assert_called_once_with(
            f"{_DYN}SS316", "SS316", revise_card="card", selection=selection)

    def test_the_main_window_switches_and_derives(self):
        from dynamat.gui.main_window import MainWindow

        tool = MagicMock()
        window = SimpleNamespace(_switch_activity=MagicMock(),
                                 activity_widgets={"bounds_derivation": tool})
        MainWindow.open_bounds_derivation(window, "selection", "card")
        window._switch_activity.assert_called_once_with("bounds_derivation")
        tool.derive_on.assert_called_once_with("selection", "card")


@pytest.fixture(autouse=True)
def _no_disk(monkeypatch):
    """No test here reads the real calibration tree."""
    from dynamat.config import config
    monkeypatch.setattr(config, "calibration_roots", lambda: ())
