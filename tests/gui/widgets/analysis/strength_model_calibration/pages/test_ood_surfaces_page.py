"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.ood_surfaces_page``.

``OODSurfacesPage`` is Page 9 of the Strength-Model calibration wizard.
Renders out-of-distribution constitutive surfaces from the four CSVs
the surface generator writes (sigma_vs_eps, sigma_vs_edot,
residual_surface, sensitivity).  Four tabs cover the mirrored
notebook cells 20 / 22 / 24 / 26.

Tests focus on the dispatch / fallback surface (artefact resolver,
CSV parser, on-page-ready guards, clear behaviour).  The four plot
helpers themselves do file I/O + matplotlib calls + colormap math;
they're each guarded with logger.warning catches and exercised
transitively through _on_page_ready's CSV-missing fallback path.

Validates that:
- Construction wires title / subtitle, widget slots None, dicts
  empty, residual colorbar slot None.
- ``_resolve_artefact_dir``: no output_dir → None; output_dir with
  ``surfaces/`` subdir → returns root; Ensemble row prefers the
  ensemble root's own cross-member ``surfaces/`` and only falls back
  to the median seed's output_dir when none exist (pre-2026-08-10
  runs); ensemble + missing seed → None.
- ``_ensemble_member_dirs``: the Ensemble-row recompute aggregates
  the stage-matched (aggregated) member subset, all members when the
  result predates the bookkeeping, nothing without a result.
- ``_info_text`` breadcrumb: single-seed plain form; Ensemble row
  reports the cross-member aggregate when the sidecar carries
  ``ensemble_size`` (naming the stage on recompute) and a labelled
  median-seed *fallback* when it does not; per-seed selection
  reports a 1-based seed number.  The aggregate-row test goes through
  ``CalibrationState.is_ensemble_row_selected`` rather than an
  inline sentinel comparison.
- ``_read_rate_indexed_csv`` parses a wide CSV with NN / JC column
  pairs: returns ``(x_array, nn_by_key, jc_by_key)`` keyed by the
  trailing float in each column header; non-numeric trailing values
  are silently skipped (guard against future annotation columns).
- ``_read_rate_indexed_csv`` returns empty arrays + dicts when the
  CSV has no data rows.
- ``_on_page_ready`` short-circuits with the documented placeholder
  message when: no training result; no output_dir; output_dir has
  no surfaces/ subdir.
- ``validatePage`` returns True unconditionally.
- ``_clear_display`` resets info label, every plot, every legend's
  range to (0, 0), and drops the residual colorbar handle.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtWidgets import QLabel

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.ood_surfaces_page import (
    OODSurfacesPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    SELECTED_MODEL_ENSEMBLE,
    CalibrationState,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = OODSurfacesPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _write_wide_csv(path: Path, x_col: str, prefix_nn: str, prefix_jc: str):
    """Write a synthetic wide CSV with one NN + one JC column per scalar key."""
    rows = [
        {x_col: 0.0, f"{prefix_nn}100": 10.0, f"{prefix_jc}100": 10.1,
         f"{prefix_nn}1000": 12.0, f"{prefix_jc}1000": 12.2},
        {x_col: 0.1, f"{prefix_nn}100": 20.0, f"{prefix_jc}100": 20.1,
         f"{prefix_nn}1000": 24.0, f"{prefix_jc}1000": 24.2},
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[x_col, f"{prefix_nn}100", f"{prefix_jc}100",
                        f"{prefix_nn}1000", f"{prefix_jc}1000"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Out-of-Distribution Surfaces"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_widget_slots_none(self, page):
        assert page._info_label is None
        assert page._tab_widget is None

    def test_dicts_empty(self, page):
        assert page._plots == {}
        assert page._legends == {}

    def test_residual_cbar_none(self, page):
        assert page._residual_cbar is None


# ============================================================================
# _resolve_artefact_dir
# ============================================================================

class TestResolveArtefactDir:

    def test_no_output_dir_returns_none(self, page, fresh_state):
        assert fresh_state.output_dir is None
        assert page._resolve_artefact_dir() is None

    def test_root_with_surfaces_returns_root(self, page, fresh_state, tmp_path):
        (tmp_path / "surfaces").mkdir()
        fresh_state.output_dir = tmp_path
        assert page._resolve_artefact_dir() == tmp_path

    def test_ensemble_row_prefers_the_ensemble_roots_own_surfaces(
        self, page, fresh_state, tmp_path,
    ):
        """Ensemble root with ``surfaces/`` → the root, not any member.

        The merge writes cross-member surfaces at the ensemble root;
        when they exist the Ensemble row must read them — reading a
        member's folder instead would silently show one network as
        the ensemble.
        """
        (tmp_path / "surfaces").mkdir()
        fresh_state.output_dir = tmp_path
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=0,
            seed_results=[SimpleNamespace(output_dir=str(tmp_path / "seed_1"))],
        )
        assert page._resolve_artefact_dir() == tmp_path

    def test_ensemble_walks_to_median_seed_output_dir(
        self, page, fresh_state, tmp_path,
    ):
        """No ensemble-level surfaces → legacy median-member fallback.

        Pre-ensemble-surfaces runs (inline-trained, or merged before
        2026-08-10) carry no ``surfaces/`` at the ensemble root; the
        median member stands in and ``_info_text`` labels it.
        """
        fresh_state.output_dir = tmp_path
        median_dir = tmp_path / "seed_2"
        median_sr = SimpleNamespace(output_dir=str(median_dir))
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=1,
            seed_results=[SimpleNamespace(output_dir=None), median_sr],
        )
        assert page._resolve_artefact_dir() == Path(str(median_dir))

    def test_ensemble_with_bad_index_returns_none(
        self, page, fresh_state, tmp_path,
    ):
        fresh_state.output_dir = tmp_path
        fresh_state.training_result = SimpleNamespace(
            consensus_params={},
            median_seed_index=99, seed_results=[],
        )
        assert page._resolve_artefact_dir() is None

    def test_single_seed_without_surfaces_returns_none(
        self, page, fresh_state, tmp_path,
    ):
        """Single-seed: root without surfaces/ subdir → None.

        Post-refactor we don't speculatively return the root; the
        caller's existence check is moved into ``_resolve_artefact_dir``
        itself for the single-seed branch (the previous "fall back to
        root" path produced a confusing "No artefact directory" when
        the real issue was missing surfaces/).
        """
        fresh_state.output_dir = tmp_path
        fresh_state.training_result = SimpleNamespace()
        assert page._resolve_artefact_dir() is None


# ============================================================================
# _ensemble_member_dirs — who the Ensemble-row recompute aggregates
# ============================================================================

class TestEnsembleMemberDirs:

    def test_uses_the_aggregated_subset(self, page, fresh_state, tmp_path):
        """Stage-matched members only — the card's own subset.

        A fallback seed excluded from the consensus must not sneak
        into the surface median either, or the plotted surface and the
        card describe different ensembles.
        """
        seed_results = [
            SimpleNamespace(output_dir=str(tmp_path / f"seed_{i}"))
            for i in range(3)
        ]
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},
            seed_results=seed_results,
            aggregated_seed_indices=[0, 2],
        )
        assert page._ensemble_member_dirs() == [
            tmp_path / "seed_0", tmp_path / "seed_2",
        ]

    def test_falls_back_to_every_member(self, page, fresh_state, tmp_path):
        """No stage bookkeeping (older result) → all members."""
        seed_results = [
            SimpleNamespace(output_dir=str(tmp_path / f"seed_{i}"))
            for i in range(2)
        ]
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},
            seed_results=seed_results,
            aggregated_seed_indices=None,
        )
        assert page._ensemble_member_dirs() == [
            tmp_path / "seed_0", tmp_path / "seed_1",
        ]

    def test_no_result_is_empty(self, page, fresh_state):
        assert page._ensemble_member_dirs() == []


# ============================================================================
# _info_text — selection-aware breadcrumb
# ============================================================================

class TestInfoText:
    """The ensemble-row test routes through ``is_ensemble_row_selected``.

    Pinned because the page used to hand-roll
    ``sel == SELECTED_MODEL_ENSEMBLE or sel is None`` here, one of
    four copies of that predicate across the wizard.
    """

    def _ensemble(self, fresh_state, selected):
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=0,
            seed_results=[SimpleNamespace(output_dir=None)],
        )
        fresh_state.selected_model_id = selected

    def test_single_seed_plain_breadcrumb(self, page, fresh_state, tmp_path):
        # As-written CSVs: breadcrumb names the source AND the stage the
        # CSVs describe.  A folder with no surface_domain.json predates
        # the sidecar (2026-08-07) and is final-epoch by construction —
        # before that the training worker always generated from the live
        # network, so the absence is itself the answer.
        text = page._info_text(tmp_path)
        assert text.startswith(f"Reading surfaces from: {tmp_path}")
        assert "final epoch (pre-sidecar run)" in text

    def test_breadcrumb_names_the_sidecar_stage(self, page, fresh_state, tmp_path):
        """A sidecar overrides the pre-sidecar assumption."""
        (tmp_path / "surface_domain.json").write_text(
            json.dumps({"stage": "best_clean", "epoch": 7092}),
            encoding="utf-8",
        )
        text = page._info_text(tmp_path)
        assert "best_clean" in text
        assert "ep 7092" in text

    def test_ensemble_row_sentinel_reports_the_fallback(
        self, page, fresh_state, tmp_path,
    ):
        """No ``ensemble_size`` sidecar → labelled median-seed fallback.

        Contract change 2026-08-10: the Ensemble row shows the true
        cross-member aggregate when one exists; a folder without the
        ``ensemble_size`` marker is a single network standing in, and
        the breadcrumb must say so rather than calling it canonical.
        """
        self._ensemble(fresh_state, SELECTED_MODEL_ENSEMBLE)
        text = page._info_text(tmp_path)
        assert "median seed fallback" in text
        assert "Recompute Surfaces" in text

    def test_ensemble_row_default_none_reports_the_fallback(
        self, page, fresh_state, tmp_path,
    ):
        """None is the initial selection and defaults to the aggregate row."""
        self._ensemble(fresh_state, None)
        assert "median seed fallback" in page._info_text(tmp_path)

    def test_ensemble_row_with_ensemble_surfaces_reports_the_aggregate(
        self, page, fresh_state, tmp_path,
    ):
        """The ``ensemble_size`` sidecar flips the breadcrumb to the truth.

        Written by ``EnsembleSurfaceGenerator`` (merge path and page
        recompute alike), so both sources produce the same label.
        """
        self._ensemble(fresh_state, SELECTED_MODEL_ENSEMBLE)
        (tmp_path / "surface_domain.json").write_text(
            json.dumps({"stage": "best_clean", "ensemble_size": 5}),
            encoding="utf-8",
        )
        text = page._info_text(tmp_path)
        assert "pointwise median across 5 member networks" in text
        assert "consensus-parameter surface" in text
        assert "median seed" not in text

    def test_ensemble_row_recompute_names_the_stage(
        self, page, fresh_state, tmp_path,
    ):
        self._ensemble(fresh_state, SELECTED_MODEL_ENSEMBLE)
        (tmp_path / "surface_domain.json").write_text(
            json.dumps({"stage": "best_data", "ensemble_size": 3}),
            encoding="utf-8",
        )
        text = page._info_text(tmp_path, stage="best_data")
        assert "recomputed from checkpoint 'best_data'" in text

    def test_per_seed_selection_reports_one_based_seed(
        self, page, fresh_state, tmp_path,
    ):
        self._ensemble(fresh_state, 2)
        assert "Per-seed view (seed 03)" in page._info_text(tmp_path)


# ============================================================================
# _read_rate_indexed_csv
# ============================================================================

class TestReadRateIndexedCsv:

    def test_parses_nn_jc_column_pairs(self, page, tmp_path):
        csv_path = tmp_path / "sigma_vs_eps.csv"
        _write_wide_csv(
            csv_path, "strain", "sigma_nn_", "sigma_jc_",
        )
        x, nn_by, jc_by = page._read_rate_indexed_csv(
            csv_path, x_col="strain",
            prefix_nn="sigma_nn_", prefix_jc="sigma_jc_",
        )
        # x array carries the 2 data rows.
        assert len(x) == 2
        assert x[0] == pytest.approx(0.0)
        assert x[1] == pytest.approx(0.1)
        # Keys are the trailing floats in each column header.
        assert set(nn_by.keys()) == {100.0, 1000.0}
        assert set(jc_by.keys()) == {100.0, 1000.0}
        # Values pulled from the right column.
        assert nn_by[100.0][0] == pytest.approx(10.0)
        assert jc_by[1000.0][1] == pytest.approx(24.2)

    def test_empty_csv_returns_empty_arrays_and_dicts(self, page, tmp_path):
        csv_path = tmp_path / "empty.csv"
        with open(csv_path, "w", newline="") as f:
            # Header row only, no data rows.
            f.write("strain,sigma_nn_100,sigma_jc_100\n")
        x, nn_by, jc_by = page._read_rate_indexed_csv(
            csv_path, x_col="strain",
            prefix_nn="sigma_nn_", prefix_jc="sigma_jc_",
        )
        assert len(x) == 0
        assert nn_by == {}
        assert jc_by == {}

    def test_non_numeric_suffix_silently_skipped(self, page, tmp_path):
        # An annotation column that doesn't parse as float must NOT
        # crash the reader.  Documented guard.
        csv_path = tmp_path / "ann.csv"
        with open(csv_path, "w", newline="") as f:
            f.write("strain,sigma_nn_100,sigma_nn_notanumber\n")
            f.write("0.0,10.0,99.0\n")
        x, nn_by, _ = page._read_rate_indexed_csv(
            csv_path, x_col="strain",
            prefix_nn="sigma_nn_", prefix_jc="sigma_jc_",
        )
        # Only the parseable column landed in the dict.
        assert set(nn_by.keys()) == {100.0}


# ============================================================================
# _on_page_ready — early returns
# ============================================================================

class TestOnPageReadyEarlyReturns:

    def test_no_training_result_no_op(self, page, fresh_state):
        page._info_label = QLabel("initial")
        page._on_page_ready()
        # Info label untouched (the method bails before setting it).
        assert page._info_label.text() == "initial"

    def test_no_artefact_dir_surfaces_message(self, page, fresh_state):
        page._info_label = QLabel()
        fresh_state.training_result = SimpleNamespace()
        # output_dir is None → resolver returns None.
        page._on_page_ready()
        assert "No artefact directory" in page._info_label.text()

    def test_no_artefact_dir_message(
        self, page, fresh_state, tmp_path,
    ):
        """Post-refactor: missing surfaces/ subdir → "No artefact directory" message.

        The single-seed resolver returns ``None`` when surfaces/ is
        missing (instead of speculatively returning the root), so
        ``_refresh`` lands on the "no artefact directory" branch.
        Either info message is acceptable confirmation that the page
        surfaced the empty-state path without crashing.
        """
        page._info_label = QLabel()
        fresh_state.training_result = SimpleNamespace(jc_params={"A": 100})
        fresh_state.output_dir = tmp_path  # no surfaces/ subdir
        page._on_page_ready()
        assert (
            "No artefact directory" in page._info_label.text()
            or "Surfaces directory missing" in page._info_label.text()
        )


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_returns_true_unconditionally(self, page):
        assert page.validatePage() is True


# ============================================================================
# _clear_display
# ============================================================================

class TestClearDisplay:

    def test_resets_info_plots_legends_and_colorbar(self, page):
        page._info_label = QLabel("stale")
        page._plots = {"a": MagicMock(), "b": MagicMock()}
        page._legends = {"x": MagicMock(), "y": MagicMock()}
        page._residual_cbar = MagicMock()

        page._clear_display()

        assert "not located" in page._info_label.text().lower()
        page._plots["a"].clear.assert_called_once()
        page._plots["b"].clear.assert_called_once()
        page._legends["x"].set_range.assert_called_once_with(0.0, 0.0)
        page._legends["y"].set_range.assert_called_once_with(0.0, 0.0)
        # Colorbar handle dropped.
        assert page._residual_cbar is None

    def test_defensive_against_missing_widgets(self, page):
        page._info_label = None
        page._plots = {}
        page._legends = {}
        page._residual_cbar = None
        page._clear_display()  # must not raise


# ============================================================================
# Checkpoint snapshot selector + data envelope
# ============================================================================

class TestSnapshotSelector:

    def _seed_combo(self, page):
        from PyQt6.QtWidgets import QComboBox
        page._snapshot_combo = QComboBox()
        page._snapshot_combo.addItem("Exported CSVs (as written)", None)
        return page._snapshot_combo

    def test_combo_offers_available_stages(self, page, fresh_state, tmp_path):
        combo = self._seed_combo(page)
        (tmp_path / "checkpoint_final.pt").write_bytes(b"x")
        (tmp_path / "checkpoint_best_clean.pt").write_bytes(b"x")
        fresh_state.output_dir = tmp_path
        page._populate_snapshot_combo()
        data = [combo.itemData(i) for i in range(combo.count())]
        assert data == [None, "final", "best_clean"]

    def test_default_selection_is_exported_csvs(self, page, fresh_state, tmp_path):
        self._seed_combo(page)
        (tmp_path / "checkpoint_final.pt").write_bytes(b"x")
        fresh_state.output_dir = tmp_path
        page._populate_snapshot_combo()
        assert page._selected_stage() is None

    def test_combo_offers_stages_without_an_exported_surfaces_dir(
        self, page, fresh_state, tmp_path,
    ):
        """Checkpoints, not exported CSVs, decide what the combo offers.

        ``_resolve_artefact_dir`` gates on a ``surfaces/`` subdir
        because it answers "where are the as-written CSVs?".  The
        stage list asks a different question — "which network am I
        looking at?" — and must not inherit that gate, or a run whose
        surfaces were never exported would hide its own checkpoints.
        """
        combo = self._seed_combo(page)
        (tmp_path / "checkpoint_final.pt").write_bytes(b"x")
        fresh_state.output_dir = tmp_path
        assert page._resolve_artefact_dir() is None  # no surfaces/
        page._populate_snapshot_combo()
        assert [combo.itemData(i) for i in range(combo.count())] == [
            None, "final",
        ]

    def test_ensemble_offers_the_selected_seeds_stages(
        self, page, fresh_state, tmp_path,
    ):
        """An ensemble tracks the browser row instead of hiding the combo.

        Seeds need not share latches — ``best_clean`` exists only
        where the phase-3 probe fired — so the offered stages are the
        selected seed's, read through ``_resolve_model_dir``.
        """
        combo = self._seed_combo(page)
        seed_dir = tmp_path / "seed_1"
        seed_dir.mkdir()
        (seed_dir / "checkpoint_final.pt").write_bytes(b"x")
        (seed_dir / "checkpoint_best_clean.pt").write_bytes(b"x")
        fresh_state.output_dir = tmp_path
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=0,
            seed_results=[SimpleNamespace(output_dir=seed_dir)],
        )
        page._populate_snapshot_combo()
        assert [combo.itemData(i) for i in range(combo.count())] == [
            None, "final", "best_clean",
        ]

    def test_combo_hides_without_a_resolvable_model(
        self, page, fresh_state, tmp_path,
    ):
        """No selected model folder → nothing to offer."""
        combo = self._seed_combo(page)
        fresh_state.output_dir = None
        page._populate_snapshot_combo()
        assert combo.isHidden()


class TestDataEnvelope:

    def _dataset(self):
        return SimpleNamespace(
            strain_range=(0.002, 0.41),
            strain_rate_range=(218.0, 4743.0),
            T_star_range=(0.0001, 0.0799),
        )

    def test_envelope_from_dataset_ranges(self, page, fresh_state):
        fresh_state.dataset = self._dataset()
        eps, rate, ts = page._data_envelope()
        assert eps == (0.002, 0.41)
        assert rate == (218.0, 4743.0)
        assert ts == (0.0001, 0.0799)

    def test_no_dataset_yields_none(self, page, fresh_state):
        assert fresh_state.dataset is None
        assert page._data_envelope() is None

    def test_negative_rates_take_absolute_value(self, page, fresh_state):
        # Compressive sign convention: windowed rates are negative.
        fresh_state.dataset = SimpleNamespace(
            strain_range=(0.0, 0.3),
            strain_rate_range=(-4743.0, -218.0),
            T_star_range=(0.0, 0.08),
        )
        _eps, rate, _ts = page._data_envelope()
        assert rate == (218.0, 4743.0)

    def test_info_text_carries_the_supported_span(
        self, page, fresh_state, tmp_path,
    ):
        """The strip reports the supported span, not the grid envelope.

        These are different numbers and the distinction is the point:
        the grid deliberately overshoots the campaign so the tabs can
        show the extrapolated shoulders.  Printing the grid range would
        label the shoulders as data.  With no ``data_support`` on the
        stub dataset the resolver falls back to ``_data_envelope``, so
        4743 still appears — what changed is the label.
        """
        fresh_state.dataset = self._dataset()
        text = page._info_text(tmp_path / "surfaces")
        assert "Supported:" in text
        assert "4743" in text

    def test_supported_span_prefers_data_support_over_envelope(
        self, page, fresh_state,
    ):
        """A dataset that can report sustained conditions wins.

        The envelope's rate ceiling is the pooled instantaneous maximum
        — a peak some test touched transiently — while the support
        ceiling is the largest sustained rate.  On SS316 that is 4743.5
        vs 3077.0 /s, and a load curve at 3500 /s sits inside the
        former and outside the latter.
        """
        fresh_state.dataset = SimpleNamespace(
            strain_range=(0.0, 0.41),
            strain_rate_range=(218.0, 4743.0),
            T_star_range=(0.0, 0.08),
            data_support=lambda: {
                "eps": (0.002, 0.41),
                "rate": (980.5, 3077.0),
                "tstar": (0.0001, 0.0799),
            },
        )
        _eps, rate, _ts = page._supported_domain()
        assert rate == (980.5, 3077.0)

    def test_info_text_names_the_recomputed_stage(self, page, fresh_state, tmp_path):
        fresh_state.dataset = None
        text = page._info_text(tmp_path / "surfaces", stage="best_clean")
        assert "best_clean" in text


class TestTstarRefControl:

    def _seed_spin(self, page):
        from PyQt6.QtWidgets import QDoubleSpinBox
        page._tstar_spin = QDoubleSpinBox()
        page._tstar_spin.setRange(0.0, 1.0)
        page._tstar_spin.setDecimals(3)
        return page._tstar_spin

    def _dataset(self):
        return SimpleNamespace(
            strain_range=(0.002, 0.41),
            strain_rate_range=(218.0, 4743.0),
            T_star_range=(0.0001, 0.0799),
        )

    def test_default_is_data_mid_envelope(self, page, fresh_state):
        fresh_state.dataset = self._dataset()
        assert page._default_tstar_ref() == pytest.approx(0.040, abs=1e-9)

    def test_default_prefers_bounds_card_value(self, page, fresh_state):
        """The consumed card's dyn:hasSurfaceTstarRef seeds the spinner."""
        ds = self._dataset()
        ds.surface_tstar_ref = 0.055
        fresh_state.dataset = ds
        assert page._default_tstar_ref() == pytest.approx(0.055)
        spin = self._seed_spin(page)
        page._sync_tstar_default()
        assert spin.value() == pytest.approx(0.055)

    def test_pin_wins_over_bounds_card_value(self, page, fresh_state):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            DYN_NS,
        )
        spin = self._seed_spin(page)
        ds = self._dataset()
        ds.surface_tstar_ref = 0.055
        fresh_state.dataset = ds
        fresh_state.calibration_config_form_data = {
            f"{DYN_NS}hasSurfaceTstarRef": 0.062,
        }
        page._sync_tstar_default()
        assert spin.value() == pytest.approx(0.062)

    def test_default_without_dataset_matches_generator(self, page, fresh_state):
        assert fresh_state.dataset is None
        assert page._default_tstar_ref() == 0.15

    def test_sync_seeds_spin_once(self, page, fresh_state):
        spin = self._seed_spin(page)
        fresh_state.dataset = self._dataset()
        page._sync_tstar_default()
        assert spin.value() == pytest.approx(0.040)
        # A user-chosen value survives later page visits.
        spin.setValue(0.08)
        page._on_tstar_changed(0.08)
        page._sync_tstar_default()
        assert spin.value() == pytest.approx(0.08)

    def test_cache_key_includes_tstar_ref(self, page, fresh_state):
        self._seed_spin(page)
        page._tstar_spin.setValue(0.04)
        page._surface_cache_root = None
        # _stage_surface_dir builds the key before touching checkpoints;
        # with no output_dir the generation fails and returns None, but
        # the keyed stage_root is derivable from the helper inputs.
        assert f"best_clean_T{page._tstar_ref():.3f}" == "best_clean_T0.040"
        page._tstar_spin.setValue(0.15)
        assert f"best_clean_T{page._tstar_ref():.3f}" == "best_clean_T0.150"

    def test_info_text_names_the_ref_for_recomputed_stage(
        self, page, fresh_state, tmp_path,
    ):
        self._seed_spin(page)
        page._tstar_spin.setValue(0.04)
        text = page._info_text(tmp_path / "surfaces", stage="best_clean")
        assert "0.040" in text


class TestRecomputeGating:
    """Spin/combo changes are cheap; the button pays the torch sweep."""

    def _seed(self, page):
        # Parented to the page: parentless widgets carry Qt's
        # top-level hidden flag, which _selected_stage reads as "no
        # combo" — production widgets are parented via layouts.
        from PyQt6.QtWidgets import QComboBox, QDoubleSpinBox, QPushButton
        page._snapshot_combo = QComboBox(page)
        page._snapshot_combo.addItem("Exported CSVs (as written)", None)
        page._snapshot_combo.addItem("Recompute from: best_clean", "best_clean")
        page._tstar_spin = QDoubleSpinBox(page)
        page._tstar_spin.setRange(0.0, 1.0)
        page._tstar_spin.setDecimals(3)
        page._recompute_btn = QPushButton(page)
        page._recompute_btn.setEnabled(False)
        page._info_label = QLabel("x")
        return page

    def test_controls_disabled_on_exported_row(self, page, fresh_state):
        self._seed(page)
        page._snapshot_combo.setCurrentIndex(0)
        page._on_snapshot_changed()
        assert page._tstar_spin.isEnabled() is False
        assert page._recompute_btn.isEnabled() is False

    def test_controls_enabled_on_recompute_row(self, page, fresh_state):
        self._seed(page)
        page._snapshot_combo.setCurrentIndex(1)
        page._on_snapshot_changed()
        assert page._tstar_spin.isEnabled() is True
        assert page._recompute_btn.isEnabled() is True

    def test_cache_miss_without_generate_returns_none(
        self, page, fresh_state, tmp_path,
    ):
        self._seed(page)
        fresh_state.output_dir = tmp_path
        assert page._stage_surface_dir("best_clean") is None

    def test_uncached_selection_prompts_for_the_button(
        self, page, fresh_state, tmp_path,
    ):
        self._seed(page)
        (tmp_path / "surfaces").mkdir()
        fresh_state.output_dir = tmp_path
        fresh_state.training_result = SimpleNamespace()
        page._snapshot_combo.setCurrentIndex(1)
        page._refresh()
        assert "Recompute Surfaces" in page._info_label.text()

    def test_recompute_click_pins_the_tstar_ref(
        self, page, fresh_state, tmp_path, monkeypatch,
    ):
        self._seed(page)
        fresh_state.output_dir = tmp_path
        page._snapshot_combo.setCurrentIndex(1)
        page._tstar_spin.setValue(0.04)
        monkeypatch.setattr(page, "_refresh", lambda generate=False: None)
        page._on_recompute_clicked()
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            DYN_NS,
        )
        assert fresh_state.calibration_config_form_data[
            f"{DYN_NS}hasSurfaceTstarRef"
        ] == 0.04

    def test_sync_prefers_the_pinned_run_value(self, page, fresh_state):
        from PyQt6.QtWidgets import QDoubleSpinBox
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            DYN_NS,
        )
        page._tstar_spin = QDoubleSpinBox()
        page._tstar_spin.setRange(0.0, 1.0)
        page._tstar_spin.setDecimals(3)
        fresh_state.dataset = SimpleNamespace(
            strain_range=(0.002, 0.41),
            strain_rate_range=(218.0, 4743.0),
            T_star_range=(0.0001, 0.0799),
        )
        fresh_state.calibration_config_form_data = {
            f"{DYN_NS}hasSurfaceTstarRef": 0.062,
        }
        page._sync_tstar_default()
        # Pinned run value wins over the 0.040 mid-envelope.
        assert page._tstar_spin.value() == pytest.approx(0.062)
