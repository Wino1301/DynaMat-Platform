"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.dataset_exploration_page``.

``DatasetExplorationPage`` is Page 2 of the Strength-Model calibration wizard.
Consumes the filter + gate state populated by Page 1, calls the
data-loader worker, and renders the loaded ``CalibrationDataset`` as
a horizontal split: Load Data + manifest table on the left, three
preview tabs on the right.

Heavy ``_setup_ui`` builds three plot widgets in a QTabWidget; per-
method tests stub the relevant widgets onto the page instance and
mock the loader worker.  ``CalibrationDataset`` and ``TestData`` are
duck-typed as ``SimpleNamespace`` instances with the documented
fields the page reads (``tests``, ``manifest``, ``test_id``,
``strain`` / ``stress`` arrays, etc).

Validates that:
- Construction wires title / subtitle, widget slots None, plot /
  legend dicts empty, worker slot None.
- ``_refresh_gate_summary`` disables the Load button + shows the "no
  material" message when ``state.material_uri`` is unset.
- ``_refresh_gate_summary`` builds the bullet-separated summary
  string from method / metric-gate / assessment-gate counts, prefers
  ``state.material_name`` over ``material_uri`` when present, and
  re-enables the Load button.
- ``_refresh_gate_summary`` omits the count strings whose source dict
  is empty (length-zero count is treated as absent).
- The curves are colored by strain rate until the user chooses another
  value; the rate is the table's, over the assessment window, not the
  mean of the whole file (2026-12-15).
- The Include boxes stay usable when the page is entered again and for a
  run swapped in by the launcher; they are locked while a saved run is
  browsed.
- A color choice redraws the plots, names the curves and titles the plot;
  an Include toggle rescales a number but keeps a category's colors.
- ``_on_load_data`` early-returns with a warning when no material is
  selected.
- ``_on_data_loaded`` hides progress, re-enables the Load button,
  stashes the dataset on state, triggers render, and updates the
  status with the included-tests count.
- ``_on_data_error`` hides progress, re-enables the Load button, and
  surfaces the documented error dialog without touching the manifest.
- ``_render_dataset`` populates the manifest table with one row per
  manifest entry (Test ID / Specimen / strain rate / FBC /
  Included / Reason), formats numeric columns, tints excluded
  rows red, and updates the summary text + color from the
  included/total counts.
- The summary names processed files that changed after their test was saved,
  and says in one line whether a reopened run's input files changed since.
- ``_render_dataset`` resets the table to zero rows before
  inserting (so repeated loads don't accumulate stale entries).
- ``_clear_display`` resets the manifest, summary label (text +
  stylesheet), and every plot in ``_plots``.
- ``validatePage`` blocks when no dataset is loaded, blocks when
  every test was excluded by gates, and passes when at least one
  test made it through.
- ``initializePage`` refreshes the gate summary; renders the
  cached dataset when present so Back+Next without changes
  preserves the manifest view.
- ``_trace_style`` returns the per-tab base styling when no row is
  selected, the thick/opaque pair for the highlighted test, and the
  dim pair for every other test.
- ``_on_manifest_row_changed`` ignores column-only moves, resolves
  the ``test_id`` from the row-parallel manifest cache, redraws from
  ``_rendered_dataset`` (not ``state.dataset``), and clears the
  highlight on a -1 row.
- ``_render_plots`` drops a highlight naming a test absent from
  ``dataset.tests`` (an excluded row) so the population renders
  un-dimmed, and emits the highlighted test last since ``add_trace``
  has no ``zorder``.
- ``_render_dataset`` drops a stale highlight and refreshes the
  manifest cache / rendered-dataset handle.
- Settings edited after the load block Next and are named in the status
  line on entry; a saved run being browsed is never blocked.
- A test whose whole window is gated away is drawn grey on the Loading
  Windows tab and named in the summary.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
)
from rdflib import URIRef

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.dataset_exploration_page import (
    _COL_INCLUDE,
    _COL_REASON,
    _COL_VALIDATION,
    DatasetExplorationPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.constants import DYN_NS
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)
from dynamat.gui.widgets.plotting import ColorByCombo, value_colors
from dynamat.models.constitutive import ParameterBounds
from dynamat.ontology.payload_checksum import DIFFERS, NOT_RECORDED, RunInputCheck
# ``TestManifestEntry`` refers to an SHPB physical test, but pytest tries
# to collect anything named ``Test*`` as a test class.  Aliasing on
# import dodges the PytestCollectionWarning, same as the loader's own
# test module does.
from dynamat.ontology.query.calibration_experiment_loader import (
    CalibrationDataset,
    TestManifestEntry as SHPBTestManifestEntry,
)


# ============================================================================
# Fixtures + helpers
# ============================================================================

@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = DatasetExplorationPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _seed_gate_widgets(page):
    """Build the two widgets _refresh_gate_summary reads."""
    page._gate_summary_label = QLabel()
    page._load_btn = QPushButton()


def _seed_manifest_widgets(page):
    """Build the table + summary label _render_dataset / _clear_display touch."""
    page._manifest_table = QTableWidget(0, 7)
    page._manifest_table.setHorizontalHeaderLabels([
        "Test ID", "Specimen", "Strain Rate", "FBC", "Include", "Validation", "Reason",
    ])
    page._manifest_table.itemChanged.connect(page._on_include_toggled)
    page._summary_label = QLabel()
    page._selection_label = QLabel()
    page._color_combo = ColorByCombo()
    # Empty plot dict so _render_plots / _clear_display loops are no-ops.
    page._plots = {}
    page._legends = {}


def _uri(test_id):
    """Stable synthetic test URI for a short test id."""
    return f"https://dynamat.utep.edu/ontology#{test_id}"


def _make_manifest_entry(
    test_id="T1", specimen_id="S1", strain_rate_mean=1000.0,
    included=True, exclusion_reason=None, dqv_metrics=None,
    excluded_by_user=False, test_uri=None,
):
    """Real ``TestManifestEntry`` — not a stub.

    The page keys its Include checkboxes off ``test_uri`` and splits its
    summary on ``excluded_by_user``, so a duck-typed entry that happened
    to omit either would pass while the real page failed.  The dataclass
    is dependency-free, so there is no cost to using the real contract.
    """
    return SHPBTestManifestEntry(
        test_uri=test_uri or _uri(test_id),
        specimen_uri=_uri(specimen_id),
        test_id=test_id,
        specimen_id=specimen_id,
        strain_rate_mean=strain_rate_mean,
        included=included,
        exclusion_reason=exclusion_reason,
        dqv_metrics=dqv_metrics or {},
        excluded_by_user=excluded_by_user,
    )


def _make_dataset(manifest_entries, tests=None):
    """Real ``CalibrationDataset`` carrying duck-typed tests.

    Real because the page calls ``with_exclusions`` on it: a stub would
    have to reimplement the exclusion + range-recompute semantics, and a
    reimplementation is exactly what would drift out of step with the
    source.  Material properties are filler — the page reads none of
    them.
    """
    return CalibrationDataset(
        material_uri="dyn:A356", material_name="A356",
        manifest=list(manifest_entries),
        tests=list(tests) if tests is not None else [],
        density=2700.0, specific_heat=896.0,
        melting_point=933.0, T_room=293.0,
        jc_bounds=ParameterBounds(bounds={
            "A": (0.0, 1.0), "B": (0.0, 1.0), "n": (0.0, 1.0),
            "C": (0.0, 1.0), "m": (0.0, 1.0),
        }),
    )


def _make_test_data(test_id="T1", rate=1000.0, n=50, test_uri=None):
    """Duck-typed ``TestData`` with the fields _render_plots reads.

    Carries ``test_uri`` too — ``with_exclusions`` matches on it.
    """
    w_point = np.zeros(n)
    w_point[5:n - 5] = 1.0
    return SimpleNamespace(
        test_id=test_id,
        test_uri=test_uri or _uri(test_id),
        specimen_uri=_uri(f"S_{test_id}"),
        strain=np.linspace(0.0, 0.2, n),
        stress=np.linspace(300.0, 500.0, n),
        strain_rate=np.full(n, rate),
        T_star=np.linspace(0.05, 0.2, n),
        w_point=w_point,
        assessment_mask=w_point > 0,
        loading_start=5,
        loading_end=n - 6,
        specimen_id=f"S_{test_id}",
        file_status=NOT_RECORDED,
    )


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Dataset Exploration"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_widget_slots_none(self, page):
        assert page._load_btn is None
        assert page._manifest_table is None
        assert page._summary_label is None
        assert page._selection_label is None
        assert page._gate_summary_label is None
        assert page._worker is None

    def test_selection_state_starts_empty(self, page):
        assert page._highlight_test_id is None
        assert page._manifest_cache == []
        assert page._rendered_dataset is None
        assert page._populating is False

    def test_plot_and_legend_dicts_empty(self, page):
        assert page._plots == {}
        assert page._legends == {}


# ============================================================================
# _refresh_gate_summary
# ============================================================================

class TestRefreshGateSummary:

    def test_no_material_disables_load_and_shows_message(
        self, page, fresh_state,
    ):
        _seed_gate_widgets(page)
        page._load_btn.setEnabled(True)
        # state.material_uri is None (dataclass default).
        page._refresh_gate_summary()
        assert "No material selected" in page._gate_summary_label.text()
        assert page._load_btn.isEnabled() is False

    def test_with_material_enables_load(self, page, fresh_state):
        _seed_gate_widgets(page)
        page._load_btn.setEnabled(False)
        fresh_state.material_uri = "dyn:SS316"
        fresh_state.material_name = "SS316"
        page._refresh_gate_summary()
        assert page._load_btn.isEnabled() is True

    def test_prefers_material_name_over_uri(self, page, fresh_state):
        _seed_gate_widgets(page)
        fresh_state.material_uri = "dyn:SS316"
        fresh_state.material_name = "Stainless 316"
        page._refresh_gate_summary()
        # Friendly name renders; URI is only a fallback.
        assert "Stainless 316" in page._gate_summary_label.text()
        assert "dyn:SS316" not in page._gate_summary_label.text()

    def test_falls_back_to_uri_when_name_absent(self, page, fresh_state):
        _seed_gate_widgets(page)
        fresh_state.material_uri = "dyn:SS316"
        fresh_state.material_name = None
        page._refresh_gate_summary()
        assert "dyn:SS316" in page._gate_summary_label.text()

    def test_renders_method_and_metric_counts(
        self, page, fresh_state,
    ):
        _seed_gate_widgets(page)
        fresh_state.material_uri = "dyn:SS316"
        fresh_state.material_name = "SS316"
        fresh_state.selected_method_uris = [
            "dyn:MethodA", "dyn:MethodB",
        ]
        fresh_state.quality_measurement_criteria = {"m1": "v1"}
        page._refresh_gate_summary()
        text = page._gate_summary_label.text()
        assert "2 manufacturing method" in text
        assert "1 metric gate" in text

    def test_omits_zero_count_segments(self, page, fresh_state):
        _seed_gate_widgets(page)
        fresh_state.material_uri = "dyn:SS316"
        fresh_state.material_name = "SS316"
        # No methods, no gates — every count segment omitted.
        page._refresh_gate_summary()
        text = page._gate_summary_label.text()
        assert "method" not in text
        assert "metric gate" not in text


# ============================================================================
# Color by
# ============================================================================

class TestColorBy:

    _MATERIAL = URIRef(f"{DYN_NS}hasMaterial")

    @pytest.fixture
    def shown(self, page, ontology_manager):
        """Three tests on screen: T1 and T3 of one material, T2 of another."""
        triples = [
            (URIRef(_uri(f"S_{test}")), self._MATERIAL, URIRef(_uri(material)))
            for test, material in (("T1", "SS316"), ("T2", "A356"), ("T3", "SS316"))
        ]
        for triple in triples:
            ontology_manager.graph.add(triple)
        page._setup_ui()
        page._plots = {"stress_strain": MagicMock()}
        page._on_data_loaded(_make_dataset(
            [_make_manifest_entry(t) for t in ("T1", "T2", "T3")],
            tests=[_make_test_data("T1", 500.0), _make_test_data("T2", 1500.0),
                   _make_test_data("T3", 1000.0)],
        ))
        yield page
        for triple in triples:
            ontology_manager.graph.remove(triple)

    @staticmethod
    def _drawn(page):
        """Color per curve name of the latest redraw."""
        calls = page._plots["stress_strain"].method_calls
        last_clear = max(i for i, call in enumerate(calls) if call[0] == "clear")
        return {c.kwargs["label"]: c.kwargs["color"]
                for c in calls[last_clear:] if c[0] == "add_trace"}

    def _choose(self, page, text):
        page._color_combo.setCurrentIndex(page._color_combo.findText(text))

    def test_strain_rate_first(self, shown):
        assert shown._color_combo.currentText() == "Mean Strain Rate (/s)"
        low, high, mid = value_colors([500.0, 1500.0, 1000.0])
        assert self._drawn(shown) == {"T1, 500 /s": low, "T2, 1500 /s": high, "T3, 1000 /s": mid}

    def test_rate_of_the_window_not_of_the_file(self, shown):
        # The unloading lies outside the window; its rate would pull the mean down.
        test = _make_test_data("T1", 2000.0)
        test.strain_rate[~test.assessment_mask] = 0.0
        shown._on_data_loaded(_make_dataset([_make_manifest_entry("T1")], tests=[test]))
        assert list(self._drawn(shown)) == ["T1, 2000 /s"]

    def test_another_value(self, shown):
        self._choose(shown, "Material")
        drawn = self._drawn(shown)
        assert list(drawn) == ["T1, SS316", "T2, A356", "T3, SS316"]
        assert drawn["T1, SS316"] == drawn["T3, SS316"] != drawn["T2, A356"]
        shown._plots["stress_strain"].set_title.assert_called_with("Stress-Strain by Material")

    def test_past_run_after_another_load(self, shown):
        # The pristine load still held is another dataset's.
        shown._render_dataset(_make_dataset(
            [_make_manifest_entry("T9")], tests=[_make_test_data("T9", 700.0)]))
        assert list(self._drawn(shown)) == ["T9, 700 /s"]

    def test_include_toggle(self, shown):
        self._choose(shown, "Material")
        before = self._drawn(shown)["T1, SS316"]
        shown._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Unchecked)
        assert self._drawn(shown) == {"T1, SS316": before, "T3, SS316": before}
        self._choose(shown, "Mean Strain Rate (/s)")
        assert list(self._drawn(shown).values()) == value_colors([500.0, 1000.0])


# ============================================================================
# _on_load_data
# ============================================================================

class TestOnLoadData:

    def test_no_material_warns_and_returns(self, page, fresh_state, monkeypatch):
        _seed_gate_widgets(page)
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_load_data()
        assert len(warnings) == 1
        assert warnings[0][0] == "No Material"
        # No worker was constructed.
        assert page._worker is None


# ============================================================================
# _on_data_loaded
# ============================================================================

class TestOnDataLoaded:

    def test_stashes_dataset_and_updates_state(
        self, page, fresh_state, monkeypatch,
    ):
        _seed_gate_widgets(page)
        _seed_manifest_widgets(page)
        fresh_state.material_name = "SS316"
        # Stub _render_dataset to bypass the heavy manifest renderer
        # in this signal-handler test (rendering is exercised by its
        # own block below).
        rendered: list = []
        monkeypatch.setattr(
            page, "_render_dataset", lambda ds: rendered.append(ds),
        )
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(included=True),
                _make_manifest_entry(test_id="T2", included=False),
            ],
            tests=[SimpleNamespace(test_id="T1")],
        )
        page._on_data_loaded(dataset)
        assert fresh_state.dataset is dataset
        assert rendered == [dataset]
        assert page._load_btn.isEnabled() is True


# ============================================================================
# _on_data_error
# ============================================================================

class TestOnDataError:

    def test_surfaces_error_dialog_and_reenables_load(
        self, page, monkeypatch,
    ):
        _seed_gate_widgets(page)
        page._load_btn.setEnabled(False)
        shown: list = []
        monkeypatch.setattr(
            page, "show_error",
            lambda *args: shown.append(args),
        )
        page._on_data_error("synthetic loader failure")
        assert page._load_btn.isEnabled() is True
        assert len(shown) == 1
        assert shown[0][0] == "Data Loading Error"
        # The error message itself appears as the third positional arg
        # (title, summary, detail).
        assert "synthetic loader failure" in shown[0][2]


# ============================================================================
# _render_dataset
# ============================================================================

class TestRenderDataset:

    def test_populates_one_row_per_entry(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(test_id="T1"),
                _make_manifest_entry(test_id="T2", included=False, exclusion_reason="QM below"),
                _make_manifest_entry(test_id="T3"),
            ],
            tests=[_make_test_data("T1"), _make_test_data("T3")],
        )
        page._render_dataset(dataset)
        assert page._manifest_table.rowCount() == 3

    def test_resets_table_before_repopulating(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        # Pre-populate with stale rows.
        page._manifest_table.insertRow(0)
        page._manifest_table.insertRow(0)
        # Load a new dataset with a single entry — table should hold
        # exactly 1 row afterwards, not 3.
        dataset = _make_dataset(
            manifest_entries=[_make_manifest_entry()],
            tests=[],
        )
        page._render_dataset(dataset)
        assert page._manifest_table.rowCount() == 1

    def test_excluded_rows_unchecked_and_red_tinted(self, page, monkeypatch):
        """The Include column shows exclusion as an unchecked, red, locked box.

        With no pristine dataset staged, every row is gate-excluded as
        far as the page is concerned, so both rows are locked — the
        check state is what distinguishes them.
        """
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(test_id="T_ok", included=True),
                _make_manifest_entry(test_id="T_bad", included=False),
            ],
            tests=[_make_test_data(test_id="T_ok")],
        )
        page._render_dataset(dataset)
        # Row 1 ("T_bad") is the excluded row; column 4 is "Include".
        excluded_item = page._manifest_table.item(1, 4)
        assert excluded_item.checkState() == Qt.CheckState.Unchecked
        assert page._manifest_table.item(0, 4).checkState() == Qt.CheckState.Checked
        # Foreground brush carries the red tint.
        assert excluded_item.foreground().color() == Qt.GlobalColor.red.value \
            or excluded_item.foreground().color().red() > excluded_item.foreground().color().green()

    def test_strain_rate_em_dash_when_missing(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(strain_rate_mean=None),
            ],
            tests=[],
        )
        page._render_dataset(dataset)
        assert page._manifest_table.item(0, 2).text() == "—"

    def test_fbc_metric_formatted_or_em_dash(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        fbc_uri = f"{DYN_NS}Metric_FBC_Plateau"
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(
                    test_id="with_fbc", dqv_metrics={fbc_uri: 0.123456},
                ),
                _make_manifest_entry(test_id="no_fbc", dqv_metrics={}),
            ],
            tests=[],
        )
        page._render_dataset(dataset)
        # %.3f formatting on the FBC value column (col 3).
        assert page._manifest_table.item(0, 3).text() == "0.123"
        # Missing entry → em-dash placeholder.
        assert page._manifest_table.item(1, 3).text() == "—"

    def test_summary_says_which_files_changed(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        tests = [_make_test_data("T1"), _make_test_data("T2")]
        dataset = _make_dataset(
            manifest_entries=[_make_manifest_entry(test_id=t.test_id) for t in tests], tests=tests)
        page._render_dataset(dataset)
        assert page._summary_label.text().count("\n") == 0     # nothing to report

        tests[1].file_status = DIFFERS
        page.state.input_check = RunInputCheck(recorded=2, changed=(_uri("T1_SHPBTest_processed_csv"),))
        page._render_dataset(dataset)
        assert page._summary_label.text().split("\n")[1:] == [
            "1 processed files changed after their test was saved: S_T2",
            "1 of 2 input files changed since the saved run: T1",
        ]
        assert page._manifest_table.rowCount() == 2     # nothing is dropped

    def test_summary_label_counts_included_excluded_total(
        self, page, monkeypatch,
    ):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(test_id="T1"),
                _make_manifest_entry(test_id="T2"),
                _make_manifest_entry(test_id="T3", included=False),
            ],
            tests=[_make_test_data("T1"), _make_test_data("T2")],
        )
        page._render_dataset(dataset)
        text = page._summary_label.text()
        # "2 tests included, 1 excluded (3 total)"
        assert "2 tests included" in text
        assert "1 excluded" in text
        assert "3 total" in text
        # Green styling when at least one test included.
        assert "green" in page._summary_label.styleSheet()

    def test_zero_included_summary_red(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(included=False),
            ],
            tests=[],
        )
        page._render_dataset(dataset)
        assert "red" in page._summary_label.styleSheet()


# ============================================================================
# Manual exclusion — the Include checkbox column
# ============================================================================

def _seed_loaded_page(page, monkeypatch, gate_excluded=True):
    """Drive a page through a load of 2 good tests (+1 gate-excluded).

    Goes through ``_on_data_loaded`` rather than ``_render_dataset``, the
    way the real load path does.
    """
    monkeypatch.setattr(page, "_render_plots", lambda ds: None)
    monkeypatch.setattr(page, "hide_progress", lambda: None)
    monkeypatch.setattr(page, "set_status", lambda msg: None)
    _seed_manifest_widgets(page)
    page._load_btn = QPushButton()

    entries = [_make_manifest_entry(test_id="T1"), _make_manifest_entry(test_id="T2")]
    if gate_excluded:
        entries.append(
            _make_manifest_entry(
                test_id="T3", included=False, exclusion_reason="failed DQV gate",
            )
        )
    dataset = _make_dataset(
        manifest_entries=entries,
        tests=[_make_test_data(test_id="T1"), _make_test_data(test_id="T2", rate=2000.0)],
    )
    page._on_data_loaded(dataset)
    return dataset


class TestIncludeCheckboxFlags:

    def test_gate_excluded_row_is_not_user_checkable(self, page, monkeypatch):
        """A DQV rejection is not the operator's to overturn from here."""
        _seed_loaded_page(page, monkeypatch)
        item = page._manifest_table.item(2, 4)
        assert not (item.flags() & Qt.ItemFlag.ItemIsUserCheckable)

    def test_included_rows_are_user_checkable(self, page, monkeypatch):
        _seed_loaded_page(page, monkeypatch)
        for row in (0, 1):
            item = page._manifest_table.item(row, 4)
            assert item.flags() & Qt.ItemFlag.ItemIsUserCheckable

    def test_rows_are_locked_while_browsing_a_saved_run(self, page, monkeypatch):
        """Its results belong to the tests it was calibrated on."""
        page.set_view_mode(True)
        _seed_loaded_page(page, monkeypatch)
        items = [page._manifest_table.item(row, 4) for row in range(3)]
        assert not any(i.flags() & Qt.ItemFlag.ItemIsUserCheckable for i in items)
        # The reason given is the saved run, except where a gate is to blame.
        assert ["saved run" in i.toolTip() for i in items] == [True, True, False]


class TestIncludeToggle:

    def test_unchecking_records_the_uri_on_state(
        self, page, fresh_state, monkeypatch,
    ):
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Unchecked)
        assert fresh_state.excluded_test_uris == [_uri("T2")]

    def test_unchecking_drops_the_test_from_the_dataset(
        self, page, fresh_state, monkeypatch,
    ):
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Unchecked)
        assert [t.test_id for t in fresh_state.dataset.tests] == ["T1"]

    def test_rechecking_restores_the_test(
        self, page, fresh_state, monkeypatch,
    ):
        """Re-derivation runs off the pristine load, so this is reversible."""
        _seed_loaded_page(page, monkeypatch)
        item = page._manifest_table.item(1, 4)
        item.setCheckState(Qt.CheckState.Unchecked)
        item.setCheckState(Qt.CheckState.Checked)
        assert [t.test_id for t in fresh_state.dataset.tests] == ["T1", "T2"]
        assert fresh_state.excluded_test_uris is None

    def test_reason_cell_updated_in_place(self, page, monkeypatch):
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Unchecked)
        assert page._manifest_table.item(1, _COL_REASON).text() == "excluded by user"

    def test_gate_reason_survives_a_neighbour_toggle(self, page, monkeypatch):
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Unchecked)
        assert page._manifest_table.item(2, _COL_REASON).text() == "failed DQV gate"

    def test_row_count_unchanged_by_a_toggle(self, page, monkeypatch):
        """The table is edited in place — rebuilding would fight the click."""
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(0, 4).setCheckState(Qt.CheckState.Unchecked)
        assert page._manifest_table.rowCount() == 3

    def test_manifest_cache_stays_row_aligned(self, page, monkeypatch):
        """The selection handler indexes this cache by row."""
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(0, 4).setCheckState(Qt.CheckState.Unchecked)
        assert [e.test_id for e in page._manifest_cache] == ["T1", "T2", "T3"]

    def test_summary_separates_manual_from_gate_exclusions(
        self, page, monkeypatch,
    ):
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Unchecked)
        text = page._summary_label.text()
        assert "1 tests included" in text
        assert "1 excluded by gates" in text
        assert "1 excluded by you" in text

    def test_normalisation_ranges_follow_the_toggle(
        self, page, fresh_state, monkeypatch,
    ):
        """The dropped test's rate span must leave the training ranges."""
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Unchecked)
        assert fresh_state.dataset.strain_rate_range == pytest.approx(
            (1000.0, 1000.0)
        )


class TestValidationToggle:
    """The Validation column holds a test out of training without excluding it (H34)."""

    def test_checking_holds_the_test_out(self, page, fresh_state, monkeypatch):
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(1, _COL_VALIDATION).setCheckState(Qt.CheckState.Checked)
        assert fresh_state.validation_test_uris == [_uri("T2")]
        assert fresh_state.excluded_test_uris is None
        assert [t.test_id for t in fresh_state.dataset.tests] == ["T1"]
        assert [t.test_id for t in fresh_state.dataset.validation_tests] == ["T2"]
        assert page._manifest_table.item(1, _COL_REASON).text() == "validation set"

    def test_a_held_out_rows_include_box_is_cleared_and_locked(self, page, monkeypatch):
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(1, _COL_VALIDATION).setCheckState(Qt.CheckState.Checked)
        include = page._manifest_table.item(1, _COL_INCLUDE)
        assert include.checkState() == Qt.CheckState.Unchecked
        assert not include.flags() & Qt.ItemFlag.ItemIsUserCheckable

    def test_unchecking_puts_the_test_back_in_training(self, page, fresh_state, monkeypatch):
        _seed_loaded_page(page, monkeypatch)
        item = page._manifest_table.item(1, _COL_VALIDATION)
        item.setCheckState(Qt.CheckState.Checked)
        item.setCheckState(Qt.CheckState.Unchecked)
        assert [t.test_id for t in fresh_state.dataset.tests] == ["T1", "T2"]
        assert fresh_state.validation_test_uris is None
        assert fresh_state.excluded_test_uris is None
        include = page._manifest_table.item(1, _COL_INCLUDE)
        assert include.checkState() == Qt.CheckState.Checked
        assert include.flags() & Qt.ItemFlag.ItemIsUserCheckable

    def test_an_excluded_test_held_out_is_not_also_excluded(self, page, fresh_state, monkeypatch):
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(1, _COL_INCLUDE).setCheckState(Qt.CheckState.Unchecked)
        page._manifest_table.item(1, _COL_VALIDATION).setCheckState(Qt.CheckState.Checked)
        assert fresh_state.validation_test_uris == [_uri("T2")]
        assert fresh_state.excluded_test_uris is None

    def test_a_gate_excluded_row_cannot_be_held_out(self, page, monkeypatch):
        _seed_loaded_page(page, monkeypatch)
        item = page._manifest_table.item(2, _COL_VALIDATION)
        assert not item.flags() & Qt.ItemFlag.ItemIsUserCheckable

    def test_summary_counts_the_held_out_tests(self, page, monkeypatch):
        _seed_loaded_page(page, monkeypatch)
        page._manifest_table.item(1, _COL_VALIDATION).setCheckState(Qt.CheckState.Checked)
        text = page._summary_label.text()
        assert "1 tests included" in text
        assert "1 held out for validation" in text
        assert "1 excluded by gates" in text

    def test_a_load_reapplies_the_state_set(self, page, fresh_state, monkeypatch):
        fresh_state.validation_test_uris = [_uri("T2")]
        _seed_loaded_page(page, monkeypatch)
        assert [t.test_id for t in fresh_state.dataset.validation_tests] == ["T2"]
        assert page._manifest_table.item(1, _COL_VALIDATION).checkState() == Qt.CheckState.Checked


class TestIncludeAfterReentry:
    """The boxes locked after Back + Next until the next load (2026-12-15)."""

    @staticmethod
    def _checkable(page):
        table = page._manifest_table
        return [bool(table.item(row, 4).flags() & Qt.ItemFlag.ItemIsUserCheckable)
                for row in range(table.rowCount())]

    def test_back_and_next(self, page, fresh_state, monkeypatch):
        _seed_loaded_page(page, monkeypatch)
        _seed_gate_widgets(page)
        page._initialized = True
        page._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Unchecked)

        page.initializePage()

        assert self._checkable(page) == [True, True, False]
        assert page._manifest_table.item(1, 4).checkState() == Qt.CheckState.Unchecked
        page._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Checked)
        assert [t.test_id for t in fresh_state.dataset.tests] == ["T1", "T2"]

    def test_another_run_in_the_same_page(self, page, fresh_state, monkeypatch):
        """A forked run brings its own excluded tests, not the last load's."""
        _seed_loaded_page(page, monkeypatch)
        forked = _make_dataset(
            [_make_manifest_entry("T8"), _make_manifest_entry("T9")],
            tests=[_make_test_data("T8"), _make_test_data("T9")],
        ).with_exclusions([_uri("T9")])
        fresh_state.dataset = forked
        page._render_dataset(forked)
        assert self._checkable(page) == [True, True]
        page._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Checked)
        assert [t.test_id for t in fresh_state.dataset.tests] == ["T8", "T9"]

    def test_a_dropped_dataset_stays_dropped(self, page, fresh_state, monkeypatch):
        """The next page drops it when the new model has no bounds."""
        _seed_loaded_page(page, monkeypatch)
        fresh_state.dataset = None
        page._manifest_table.item(1, 4).setCheckState(Qt.CheckState.Unchecked)
        assert fresh_state.dataset is None
        assert fresh_state.excluded_test_uris == [_uri("T2")]


class TestExclusionsSurviveReload:

    def test_load_reapplies_existing_exclusions(
        self, page, fresh_state, monkeypatch,
    ):
        """Reloading after a gate tweak must not silently re-admit a drop."""
        fresh_state.excluded_test_uris = [_uri("T2")]
        _seed_loaded_page(page, monkeypatch)
        assert [t.test_id for t in fresh_state.dataset.tests] == ["T1"]
        assert page._manifest_table.item(1, 4).checkState() == Qt.CheckState.Unchecked

    def test_stale_exclusion_uri_does_not_break_the_load(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.excluded_test_uris = [_uri("T_GONE")]
        _seed_loaded_page(page, monkeypatch)
        assert len(fresh_state.dataset.tests) == 2


# ============================================================================
# Manifest selection → plot highlight
# ============================================================================

class TestTraceStyle:

    def test_base_styling_when_nothing_selected(self, page):
        assert page._trace_style("T1", 1.2, 0.85) == (1.2, 0.85)

    def test_selected_test_thick_and_opaque(self, page):
        page._highlight_test_id = "T1"
        lw, alpha = page._trace_style("T1", 1.2, 0.85)
        assert alpha == 1.0
        assert lw > 1.2

    def test_other_tests_dimmed(self, page):
        page._highlight_test_id = "T1"
        lw, alpha = page._trace_style("T2", 1.2, 0.85)
        assert alpha < 0.85
        assert lw < 1.2

    def test_dim_keeps_rate_colour_out_of_scope(self, page):
        # The helper returns geometry only — colour stays the caller's
        # plasma mapping so the ColormapLegend keeps its meaning while
        # a row is selected.
        page._highlight_test_id = "T1"
        assert len(page._trace_style("T2", 1.0, 0.9)) == 2


class TestOnManifestRowChanged:

    def _prime(self, page, monkeypatch, included=True):
        _seed_manifest_widgets(page)
        page._manifest_cache = [
            _make_manifest_entry(test_id="T1"),
            _make_manifest_entry(
                test_id="T2", included=included,
                exclusion_reason=None if included else "FBC below gate",
            ),
        ]
        page._rendered_dataset = _make_dataset(
            manifest_entries=page._manifest_cache,
            tests=[_make_test_data("T1"), _make_test_data("T2")],
        )
        rendered: list = []
        monkeypatch.setattr(
            page, "_render_plots", lambda ds: rendered.append(ds),
        )
        return rendered

    def test_column_only_move_is_ignored(self, page, monkeypatch):
        rendered = self._prime(page, monkeypatch)
        page._highlight_test_id = "T1"
        page._on_manifest_row_changed(0, 3, 0, 0)
        assert page._highlight_test_id == "T1"
        assert rendered == []

    def test_populating_guard_blocks_redraw(self, page, monkeypatch):
        # setRowCount(0) emits currentCellChanged mid-populate; the
        # guard keeps that from re-rendering against a half-built table.
        rendered = self._prime(page, monkeypatch)
        page._populating = True
        page._on_manifest_row_changed(1, 0, 0, 0)
        assert rendered == []
        assert page._highlight_test_id is None

    def test_row_change_sets_highlight_and_redraws(self, page, monkeypatch):
        rendered = self._prime(page, monkeypatch)
        page._on_manifest_row_changed(1, 0, 0, 0)
        assert page._highlight_test_id == "T2"
        assert rendered == [page._rendered_dataset]

    def test_redraws_from_rendered_dataset_not_state(
        self, page, fresh_state, monkeypatch,
    ):
        # state.dataset can lag the table (e.g. a page never wired to
        # the loader); the handler must use what it actually drew.
        rendered = self._prime(page, monkeypatch)
        fresh_state.dataset = _make_dataset(manifest_entries=[], tests=[])
        page._on_manifest_row_changed(0, 0, 1, 0)
        assert rendered == [page._rendered_dataset]
        assert rendered[0] is not fresh_state.dataset

    def test_cleared_selection_resets_highlight(self, page, monkeypatch):
        rendered = self._prime(page, monkeypatch)
        page._highlight_test_id = "T1"
        page._on_manifest_row_changed(-1, -1, 0, 0)
        assert page._highlight_test_id is None
        assert "Selected: —" in page._selection_label.text()
        assert rendered == [page._rendered_dataset]

    def test_out_of_range_row_is_a_no_op(self, page, monkeypatch):
        rendered = self._prime(page, monkeypatch)
        page._on_manifest_row_changed(99, 0, 0, 0)
        assert page._highlight_test_id is None
        assert rendered == []

    def test_included_row_label(self, page, monkeypatch):
        self._prime(page, monkeypatch)
        page._on_manifest_row_changed(0, 0, -1, -1)
        text = page._selection_label.text()
        assert "T1" in text
        assert "included" in text
        # White (not the idle gray italic) once a row lands.
        assert "white" in page._selection_label.styleSheet()

    def test_excluded_row_label_explains_missing_curve(
        self, page, monkeypatch,
    ):
        self._prime(page, monkeypatch, included=False)
        page._on_manifest_row_changed(1, 0, 0, 0)
        text = page._selection_label.text()
        assert "not plotted" in text
        assert "FBC below gate" in text


class TestRenderPlotsHighlight:

    def _plots(self, page):
        page._plots = {
            "stress_strain": MagicMock(),
            "adiabatic": MagicMock(),
            "loading_windows": MagicMock(),
        }
        page._legends = {}
        page._color_combo = ColorByCombo()
        return page._plots

    @staticmethod
    def _render(page, dataset):
        page._offer_color_fields(dataset)
        page._render_plots(dataset)

    def test_excluded_selection_clears_highlight(self, page):
        # T_excluded has no entry in dataset.tests — leaving the
        # highlight set would dim every curve with nothing lit.
        self._plots(page)
        page._highlight_test_id = "T_excluded"
        self._render(page, _make_dataset([], tests=[_make_test_data("T1")]))
        assert page._highlight_test_id is None

    def test_highlighted_test_drawn_last(self, page):
        plots = self._plots(page)
        page._highlight_test_id = "T1"
        self._render(
            page,
            _make_dataset(
                [],
                tests=[
                    _make_test_data("T1", rate=500.0),
                    _make_test_data("T2", rate=1500.0),
                    _make_test_data("T3", rate=3000.0),
                ],
            )
        )
        # add_trace has no zorder — call order is draw order, so the
        # selected test must be the final labelled trace.
        labels = [
            call.kwargs.get("label")
            for call in plots["stress_strain"].add_trace.call_args_list
        ]
        assert labels == ["T2, 1500 /s", "T3, 3000 /s", "T1, 500 /s"]

    def test_dimmed_and_highlighted_widths_differ(self, page):
        plots = self._plots(page)
        page._highlight_test_id = "T2"
        self._render(
            page,
            _make_dataset(
                [],
                tests=[_make_test_data("T1", 500.0), _make_test_data("T2", 1500.0)],
            )
        )
        by_label = {
            call.kwargs["label"].split(",")[0]: call.kwargs
            for call in plots["stress_strain"].add_trace.call_args_list
        }
        assert by_label["T2"]["alpha"] == 1.0
        assert by_label["T1"]["alpha"] < by_label["T2"]["alpha"]
        assert by_label["T1"]["linewidth"] < by_label["T2"]["linewidth"]
        # Rate colour survives the dimming.
        assert by_label["T1"]["color"] != by_label["T2"]["color"]

    def test_no_highlight_keeps_original_order_and_base_style(self, page):
        plots = self._plots(page)
        self._render(
            page,
            _make_dataset(
                [],
                tests=[_make_test_data("T1", 500.0), _make_test_data("T2", 1500.0)],
            )
        )
        calls = plots["stress_strain"].add_trace.call_args_list
        assert [c.kwargs["label"] for c in calls] == ["T1, 500 /s", "T2, 1500 /s"]
        assert {c.kwargs["alpha"] for c in calls} == {0.85}


class TestRenderDatasetSelectionReset:

    def test_drops_stale_highlight_and_caches_manifest(
        self, page, monkeypatch,
    ):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        page._highlight_test_id = "T_from_previous_load"
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(test_id="T1"),
                _make_manifest_entry(test_id="T2"),
            ],
            tests=[_make_test_data("T1"), _make_test_data("T2")],
        )
        page._render_dataset(dataset)
        assert page._highlight_test_id is None
        assert page._rendered_dataset is dataset
        assert [e.test_id for e in page._manifest_cache] == ["T1", "T2"]
        assert page._populating is False

    def test_selection_label_returns_to_idle(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        page._selection_label.setText("Selected: T_old")
        page._selection_label.setStyleSheet("color: white; padding: 4px;")
        page._render_dataset(_make_dataset([_make_manifest_entry()], tests=[]))
        assert "Selected: —" in page._selection_label.text()
        assert "italic" in page._selection_label.styleSheet()


# ============================================================================
# _clear_display
# ============================================================================

class TestClearDisplay:

    def test_resets_table_summary_and_plots(self, page):
        _seed_manifest_widgets(page)
        # Pre-populate
        page._manifest_table.insertRow(0)
        page._summary_label.setText("stale")
        page._summary_label.setStyleSheet("color: green;")
        page._plots = {"stress_strain": MagicMock(), "adiabatic": MagicMock()}

        page._clear_display()

        assert page._manifest_table.rowCount() == 0
        assert page._summary_label.text() == "No data loaded"
        assert "gray" in page._summary_label.styleSheet()
        page._plots["stress_strain"].clear.assert_called_once()
        page._plots["adiabatic"].clear.assert_called_once()

    def test_drops_selection_state(self, page):
        _seed_manifest_widgets(page)
        page._highlight_test_id = "T1"
        page._manifest_cache = [_make_manifest_entry()]
        page._rendered_dataset = _make_dataset([_make_manifest_entry()])
        page._clear_display()
        assert page._highlight_test_id is None
        assert page._manifest_cache == []
        assert page._rendered_dataset is None
        assert "italic" in page._selection_label.styleSheet()

    def test_defensive_against_missing_widgets(self, page):
        # Pre-_setup_ui — every slot is None / empty dict.  Method must
        # tolerate the falsy guards.
        page._manifest_table = None
        page._summary_label = None
        page._selection_label = None
        page._plots = {}
        page._clear_display()  # must not raise


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_blocks_when_no_dataset(self, page, fresh_state, monkeypatch):
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        assert page.validatePage() is False
        assert warnings[0][0] == "No Data"

    def test_blocks_when_all_tests_excluded(
        self, page, fresh_state, monkeypatch,
    ):
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        fresh_state.dataset = _make_dataset(
            manifest_entries=[_make_manifest_entry(included=False)],
            tests=[],  # documented "no tests" surface
        )
        assert page.validatePage() is False
        assert warnings[0][0] == "No Tests"

    def test_passes_with_included_tests(self, page, fresh_state):
        fresh_state.dataset = _make_dataset(
            manifest_entries=[_make_manifest_entry()],
            tests=[SimpleNamespace(test_id="T1")],
        )
        assert page.validatePage() is True


class TestSettingsChangedSinceLoad:
    """A window edited after the load reaches nothing until a reload."""

    @pytest.fixture
    def edited(self, page, fresh_state):
        from dynamat.ontology.query import CalibrationExperimentLoader

        fresh_state.material_uri = _uri("Ti6Al4V_G5")
        fresh_state.dataset = _make_dataset(
            manifest_entries=[_make_manifest_entry()], tests=[_make_test_data("T1")])
        fresh_state.dataset.load_settings = CalibrationExperimentLoader.resolve_settings(
            **fresh_state.dataset_request())
        assert page.validatePage() is True
        fresh_state.calibration_config_form_data = {
            f"{DYN_NS}hasStressDropFraction": 0.9, f"{DYN_NS}hasEquilibriumGatedStart": True}
        return page

    def test_blocks_next_and_names_the_change(self, edited, monkeypatch):
        warnings: list = []
        monkeypatch.setattr(edited, "show_warning", lambda title, msg: warnings.append((title, msg)))
        assert edited.validatePage() is False
        title, text = warnings[0]
        assert title == "Settings Changed"
        assert "drop fraction 0.8 -> 0.9" in text
        assert "start at equilibrium off -> on" in text

    def test_status_says_so_on_entry(self, edited, monkeypatch):
        said: list = []
        monkeypatch.setattr(edited, "set_status", lambda msg, is_error=False: said.append((msg, is_error)))
        edited.initializePage()
        assert "Click Load Data" in said[-1][0] and said[-1][1] is True

    def test_a_browsed_run_is_not_blocked(self, edited):
        edited._view_mode_active = True
        assert edited.validatePage() is True


class TestEmptyWindow:
    """Included, but the gates left it no points: it must not look used."""

    @pytest.fixture
    def dataset(self):
        empty = _make_test_data("T_empty")
        empty.w_point = np.zeros_like(empty.w_point)
        return _make_dataset(
            [_make_manifest_entry("T1"), _make_manifest_entry("T_empty")],
            tests=[_make_test_data("T1"), empty])

    def test_drawn_grey_only(self, page, dataset):
        page._plots = {"loading_windows": MagicMock()}
        page._color_combo = ColorByCombo()
        page._offer_color_fields(dataset)
        page._render_plots(dataset)
        calls = page._plots["loading_windows"].add_trace.call_args_list
        colored = [c for c in calls if c.kwargs["color"] != "lightgrey"]
        assert [c.kwargs["label"].split(",")[0] for c in colored] == ["T1"]
        assert any(len(c.args[0]) == 50 for c in calls if c.kwargs["color"] == "lightgrey")

    def test_named_in_the_summary(self, page, dataset):
        page._summary_label = QLabel()
        page._refresh_summary(dataset)
        assert "1 included but with no points in the loading window: T_empty" in page._summary_label.text()


# ============================================================================
# initializePage
# ============================================================================

class TestInitializePage:

    def test_refreshes_gate_summary(self, page, fresh_state, monkeypatch):
        # Bypass the BaseWizardPage _setup_ui template gate.
        page._initialized = True
        _seed_gate_widgets(page)
        called: list = []
        # Wrap _refresh_gate_summary to confirm it ran.
        original = page._refresh_gate_summary
        def _spy():
            called.append("refresh")
            return original()
        monkeypatch.setattr(page, "_refresh_gate_summary", _spy)
        page.initializePage()
        assert called == ["refresh"]

    def test_renders_cached_dataset(self, page, fresh_state, monkeypatch):
        page._initialized = True
        _seed_gate_widgets(page)
        _seed_manifest_widgets(page)
        fresh_state.dataset = _make_dataset(
            manifest_entries=[_make_manifest_entry()],
            tests=[SimpleNamespace(test_id="T1")],
        )
        rendered: list = []
        monkeypatch.setattr(
            page, "_render_dataset", lambda ds: rendered.append(ds),
        )
        page.initializePage()
        # Back+Next without changes preserves the manifest view.
        assert rendered == [fresh_state.dataset]

    def test_no_cached_dataset_skips_render(
        self, page, fresh_state, monkeypatch,
    ):
        page._initialized = True
        _seed_gate_widgets(page)
        rendered: list = []
        monkeypatch.setattr(
            page, "_render_dataset", lambda ds: rendered.append(ds),
        )
        # state.dataset is None (dataclass default).
        page.initializePage()
        assert rendered == []
