"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.dqv_setup_page``.

``DQVSetupPage`` is Page 1 of the Strength-Model calibration wizard.  The
user picks a material, optionally filters by manufacturing method,
configures DQV gates, reviews the JC parameter bounds the ontology
will resolve at fit time, and fills in the ``dyn:CalibrationConfig``
form.  No data is loaded here — that happens on Page 2.

Heavy ``_setup_ui`` is deferred to ``initializePage`` per
``BaseWizardPage`` — direct construction is safe and lets us exercise
the pure-logic surface (SPARQL helper + cache, method-batch
intersection, state save / validate) without launching the form
builder.  Tests that need widget state stub the relevant attributes
onto the page instance via ``SimpleNamespace`` or real widgets.

Validates that:
- Construction wires title / subtitle, materials cache empty, batch
  cache empty.
- ``_query_batches_for_material`` issues exactly one SPARQL call per
  material (caches per material_uri), aggregates duplicate methods
  per batch (no dup entries within a batch's methods list), and
  returns ``[]`` on SPARQL error without raising.
- ``_resolve_batch_uris_for_methods`` returns ``None`` for empty
  method list (loader semantics: no filter), returns ``None`` when
  no batches match (the ``or None`` falsey fallback), and returns
  the intersection list when methods overlap.
- ``_get_selected_method_uris`` reads checked items + their UserRole
  URI from the manufacturing-method list, skipping unchecked rows
  and items with no URI payload.
- ``_clear_bounds`` resets all 5 rows' lower/upper cells to the
  em-dash placeholder.
- ``_save_state`` is a no-op when ``state.material_uri`` is unset
  (Next was blocked, no widget state to save); when material set,
  it populates the 5 documented state outputs (``selected_method_uris``,
  ``batch_uris``, ``quality_measurement_criteria``,
  ``quality_assessment_criteria``, ``calibration_config_form_data``).
- ``_save_state`` coerces empty gate criteria dicts to ``None`` via
  the documented ``... or None`` short-circuit.
- ``_save_state`` *merges* into ``calibration_config_form_data``
  rather than replacing it: keys this page's form does not render
  (Page 9's ``dyn:hasSurfaceTstarRef``, Page 10's
  ``dyn:hasForwardEvalPoints`` / ``dyn:hasForwardCheckpoint``, the
  Export page's ``dyn:hasExportSnapshot``) survive Back-navigation
  through this page, while keys it does render are taken from the
  form even when cleared — the split is by ownership, since
  ``extract_form_data`` omits empty fields and a plain ``update``
  would resurrect a deleted value.  A form with no ``form_fields``
  degrades to the pre-fix overlay rather than raising.
- ``validatePage`` returns ``False`` and surfaces a warning when no
  material is selected; returns ``True`` and saves state when set.
- ``cleanupPage`` delegates to ``_save_state`` (Back navigation must
  preserve user input).
- ``_on_material_changed`` with URI=None clears the method list and
  bounds; with valid URI updates state attrs and triggers the
  downstream populate / bounds calls.
- The specimen-batch filter: ``_get_selected_batch_uris`` reads checked
  rows (and tolerates the widget being absent), ``_populate_batches``
  narrows the roster to the checked methods while preserving existing
  checks, and ``_resolve_batch_filter`` intersects the two controls —
  ``None`` when neither constrains anything, and an empty **list**
  (not ``None``) when they contradict, which ``validatePage`` turns
  into a blocking warning so a falsy filter never reaches the loader
  and widens back to every batch.
- ``_restore_state`` re-checks the batch rows named by
  ``state.batch_uris`` and clears stale checks, so a run loaded from
  disk shows the filter it was trained with.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QListWidget,
    QListWidgetItem,
    QTableWidget,
    QTableWidgetItem,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.dqv_setup_page import (
    DQVSetupPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    DYN_NS,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_state():
    """Real CalibrationState — the page mutates the documented attrs."""
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = DQVSetupPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "DQV Setup"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_materials_cache_starts_empty(self, page):
        assert page._materials == []

    def test_batch_cache_starts_empty(self, page):
        assert page._batch_cache == {}

    def test_widget_slots_start_none(self, page):
        # Widget attrs are typed Optional and stay None until _setup_ui.
        assert page._material_combo is None
        assert page._mfg_method_list is None
        assert page._metric_gate is None
        assert page._assessment_gate is None
        assert page._bounds_table is None
        assert page._calib_config_form is None
        assert page._calib_config_builder is None


# ============================================================================
# _query_batches_for_material — SPARQL helper with cache
# ============================================================================

class TestQueryBatchesForMaterial:

    def test_returns_empty_on_sparql_error(self, page, monkeypatch):
        # SPARQL failure must not propagate — page surfaces the error
        # via logger and returns []. Cache the empty result so retries
        # don't keep re-issuing the failing query.
        def _raise(*args, **kwargs):
            raise RuntimeError("synthetic SPARQL failure")
        monkeypatch.setattr(
            page.ontology_manager.sparql_executor, "execute_query", _raise,
        )
        result = page._query_batches_for_material("dyn:SomeMaterial")
        assert result == []
        assert page._batch_cache["dyn:SomeMaterial"] == []

    def test_caches_per_material(self, page, monkeypatch):
        # Repeated calls for the same material must not re-execute the
        # SPARQL query — the cache lookup happens before any binding
        # setup.
        calls = []
        original = page.ontology_manager.sparql_executor.execute_query

        def _counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(
            page.ontology_manager.sparql_executor, "execute_query", _counting,
        )
        page._query_batches_for_material("dyn:M1")
        first_count = len(calls)
        page._query_batches_for_material("dyn:M1")
        # Second call must hit cache — no new SPARQL execution.
        assert len(calls) == first_count

    def test_aggregates_methods_per_batch_without_duplicates(
        self, page, monkeypatch,
    ):
        # The SPARQL projection emits one row per (batch, method) pair;
        # the code aggregates methods under each batch and the
        # `if not any(...)` guard prevents duplicate methods landing
        # inside a single batch's methods list.
        rows = [
            {
                "batch": "dyn:Batch1",
                "batchLabel": "B1",
                "method": "dyn:MethodA",
                "methodLabel": "A",
            },
            {
                "batch": "dyn:Batch1",
                "batchLabel": "B1",
                "method": "dyn:MethodA",  # duplicate row — must be skipped
                "methodLabel": "A",
            },
            {
                "batch": "dyn:Batch1",
                "batchLabel": "B1",
                "method": "dyn:MethodB",
                "methodLabel": "B",
            },
            {
                "batch": "dyn:Batch2",
                "batchLabel": "B2",
                "method": "dyn:MethodA",
                "methodLabel": "A",
            },
        ]
        monkeypatch.setattr(
            page.ontology_manager.sparql_executor,
            "execute_query",
            lambda *a, **kw: rows,
        )
        result = page._query_batches_for_material("dyn:Mat")
        result_by_uri = {b["uri"]: b for b in result}
        assert set(result_by_uri.keys()) == {"dyn:Batch1", "dyn:Batch2"}
        b1_methods = [m["uri"] for m in result_by_uri["dyn:Batch1"]["methods"]]
        # No duplicate dyn:MethodA inside Batch1's methods list.
        assert b1_methods.count("dyn:MethodA") == 1
        assert set(b1_methods) == {"dyn:MethodA", "dyn:MethodB"}

    def test_falls_back_to_local_name_when_label_missing(
        self, page, monkeypatch,
    ):
        # The page falls back to the URI fragment when rdfs:label is
        # absent — uses split('#')[-1].
        rows = [
            {
                "batch": "https://dynamat.utep.edu/ontology#BatchNoLabel",
                "batchLabel": None,
                "method": "https://dynamat.utep.edu/ontology#MethodNoLabel",
                "methodLabel": None,
            },
        ]
        monkeypatch.setattr(
            page.ontology_manager.sparql_executor,
            "execute_query",
            lambda *a, **kw: rows,
        )
        result = page._query_batches_for_material("dyn:Mat")
        assert result[0]["label"] == "BatchNoLabel"
        assert result[0]["methods"][0]["label"] == "MethodNoLabel"


# ============================================================================
# _resolve_batch_uris_for_methods — pure-logic intersection
# ============================================================================

class TestResolveBatchUrisForMethods:

    def test_empty_method_list_returns_none(self, page):
        # Documented semantics: no methods selected = no filter
        # (loader reads None as "include all batches").
        result = page._resolve_batch_uris_for_methods("dyn:Mat", [])
        assert result is None

    def test_no_match_returns_none(self, page, monkeypatch):
        # The `or None` short-circuit converts an empty intersection
        # to None so the loader semantics stay consistent ("no
        # selection" and "no match" both mean unconstrained — but
        # the empty match also surfaces nothing for the user).
        monkeypatch.setattr(
            page, "_query_batches_for_material",
            lambda uri: [
                {"uri": "dyn:Batch1", "label": "B1",
                 "methods": [{"uri": "dyn:OtherMethod", "label": "X"}]}
            ],
        )
        result = page._resolve_batch_uris_for_methods(
            "dyn:Mat", ["dyn:MethodNotInAnyBatch"]
        )
        assert result is None

    def test_intersection_returns_matching_batch_uris(
        self, page, monkeypatch,
    ):
        monkeypatch.setattr(
            page, "_query_batches_for_material",
            lambda uri: [
                {"uri": "dyn:Batch1", "label": "B1",
                 "methods": [{"uri": "dyn:MethodA", "label": "A"}]},
                {"uri": "dyn:Batch2", "label": "B2",
                 "methods": [{"uri": "dyn:MethodB", "label": "B"}]},
                {"uri": "dyn:Batch3", "label": "B3",
                 "methods": [
                     {"uri": "dyn:MethodA", "label": "A"},
                     {"uri": "dyn:MethodB", "label": "B"},
                 ]},
            ],
        )
        result = page._resolve_batch_uris_for_methods(
            "dyn:Mat", ["dyn:MethodA"]
        )
        assert set(result) == {"dyn:Batch1", "dyn:Batch3"}

    def test_multi_method_uses_set_union_semantics(
        self, page, monkeypatch,
    ):
        # Code uses set intersection (`&`) of batch-methods × selected
        # methods — matching ANY selected method qualifies the batch.
        monkeypatch.setattr(
            page, "_query_batches_for_material",
            lambda uri: [
                {"uri": "dyn:Batch1", "label": "B1",
                 "methods": [{"uri": "dyn:MethodA", "label": "A"}]},
                {"uri": "dyn:Batch2", "label": "B2",
                 "methods": [{"uri": "dyn:MethodB", "label": "B"}]},
            ],
        )
        result = page._resolve_batch_uris_for_methods(
            "dyn:Mat", ["dyn:MethodA", "dyn:MethodB"],
        )
        assert set(result) == {"dyn:Batch1", "dyn:Batch2"}


# ============================================================================
# _get_selected_method_uris — UI helper
# ============================================================================

class TestGetSelectedMethodUris:

    def _build_method_list(self, page, items):
        """Build _mfg_method_list with (label, uri, checked) entries."""
        page._mfg_method_list = QListWidget()
        for label, uri, checked in items:
            item = QListWidgetItem(label)
            if uri is not None:
                item.setData(Qt.ItemDataRole.UserRole, uri)
            item.setFlags(
                Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
            )
            item.setCheckState(
                Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
            )
            page._mfg_method_list.addItem(item)

    def test_returns_checked_uris_only(self, page):
        self._build_method_list(page, [
            ("A", "dyn:MethodA", True),
            ("B", "dyn:MethodB", False),
            ("C", "dyn:MethodC", True),
        ])
        result = page._get_selected_method_uris()
        assert set(result) == {"dyn:MethodA", "dyn:MethodC"}

    def test_empty_list_returns_empty(self, page):
        self._build_method_list(page, [])
        assert page._get_selected_method_uris() == []

    def test_all_unchecked_returns_empty(self, page):
        self._build_method_list(page, [
            ("A", "dyn:MethodA", False),
            ("B", "dyn:MethodB", False),
        ])
        assert page._get_selected_method_uris() == []

    def test_item_without_uri_payload_is_skipped(self, page):
        # The "No manufacturing methods found" placeholder item has no
        # UserRole URI payload — it must not appear in the result even
        # if (hypothetically) checked.  The early `if uri:` guard.
        self._build_method_list(page, [
            ("placeholder", None, True),
            ("A", "dyn:MethodA", True),
        ])
        assert page._get_selected_method_uris() == ["dyn:MethodA"]


# ============================================================================
# _clear_bounds
# ============================================================================

class TestClearBounds:

    def test_no_op_when_table_missing(self, page):
        # Early return when _bounds_table is None — safe to call before
        # _setup_ui has wired the table.
        page._bounds_table = None
        page._clear_bounds()  # must not raise

    def test_resets_all_five_rows_to_em_dash(self, page):
        page._bounds_table = QTableWidget(5, 3)
        # Pre-populate with values that must be wiped.
        for row in range(5):
            page._bounds_table.setItem(row, 1, QTableWidgetItem("100"))
            page._bounds_table.setItem(row, 2, QTableWidgetItem("200"))

        page._clear_bounds()

        for row in range(5):
            assert page._bounds_table.item(row, 1).text() == "—"
            assert page._bounds_table.item(row, 2).text() == "—"


# ============================================================================
# _save_state
# ============================================================================

class TestSaveState:

    def test_no_op_without_material(self, page, fresh_state):
        # Early return when material_uri is unset — nothing to save.
        # All downstream state attrs remain at their dataclass defaults.
        assert fresh_state.material_uri is None
        page._save_state()
        assert fresh_state.selected_method_uris == []  # dataclass default
        assert fresh_state.batch_uris is None
        assert fresh_state.quality_measurement_criteria is None
        assert fresh_state.quality_assessment_criteria is None
        assert fresh_state.calibration_config_form_data is None

    def test_populates_documented_state_outputs(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.material_uri = "dyn:SomeMaterial"
        # Stub the four widget attributes the method reads.
        page._mfg_method_list = QListWidget()
        # One checked method.
        item = QListWidgetItem("X")
        item.setData(Qt.ItemDataRole.UserRole, "dyn:MethodX")
        item.setFlags(
            Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
        )
        item.setCheckState(Qt.CheckState.Checked)
        page._mfg_method_list.addItem(item)

        # Stub batches lookup so _resolve_batch_uris_for_methods can
        # return a non-empty list.
        monkeypatch.setattr(
            page, "_query_batches_for_material",
            lambda uri: [
                {"uri": "dyn:BatchY", "label": "BY",
                 "methods": [{"uri": "dyn:MethodX", "label": "X"}]},
            ],
        )

        page._metric_gate = MagicMock()
        page._metric_gate.get_criteria.return_value = {"metric": "ok"}
        page._assessment_gate = MagicMock()
        page._assessment_gate.get_criteria.return_value = {"label": "Trustable"}

        page._calib_config_builder = MagicMock()
        page._calib_config_builder.get_form_data.return_value = {
            "hasStressDropFraction": 0.1,
        }
        page._calib_config_form = MagicMock()

        page._save_state()

        assert fresh_state.selected_method_uris == ["dyn:MethodX"]
        assert fresh_state.batch_uris == ["dyn:BatchY"]
        assert fresh_state.quality_measurement_criteria == {"metric": "ok"}
        assert fresh_state.quality_assessment_criteria == {"label": "Trustable"}
        assert fresh_state.calibration_config_form_data == {
            "hasStressDropFraction": 0.1,
        }

    def test_empty_gate_criteria_coerced_to_none(
        self, page, fresh_state, monkeypatch,
    ):
        # `... or None` short-circuit: an empty dict from a gate is
        # stored as None so downstream code can do a simple
        # is-None check.
        fresh_state.material_uri = "dyn:SomeMaterial"
        page._mfg_method_list = QListWidget()
        monkeypatch.setattr(
            page, "_query_batches_for_material", lambda uri: [],
        )

        page._metric_gate = MagicMock()
        page._metric_gate.get_criteria.return_value = {}  # empty
        page._assessment_gate = MagicMock()
        page._assessment_gate.get_criteria.return_value = {}  # empty
        page._calib_config_builder = None
        page._calib_config_form = None

        page._save_state()

        assert fresh_state.quality_measurement_criteria is None
        assert fresh_state.quality_assessment_criteria is None

    def test_form_read_error_does_not_propagate(
        self, page, fresh_state, monkeypatch,
    ):
        # get_form_data raising is logged and swallowed — the rest of
        # the save still completes.
        fresh_state.material_uri = "dyn:SomeMaterial"
        page._mfg_method_list = QListWidget()
        monkeypatch.setattr(
            page, "_query_batches_for_material", lambda uri: [],
        )
        page._metric_gate = MagicMock()
        page._metric_gate.get_criteria.return_value = None
        page._assessment_gate = MagicMock()
        page._assessment_gate.get_criteria.return_value = None

        page._calib_config_builder = MagicMock()
        page._calib_config_builder.get_form_data.side_effect = RuntimeError(
            "synthetic form-read error"
        )
        page._calib_config_form = MagicMock()

        page._save_state()  # must not raise


# ============================================================================
# _save_state — non-form pins on calibration_config_form_data
# ============================================================================

class TestSaveStatePreservesNonFormPins:
    """``calibration_config_form_data`` is shared, not owned by this page.

    Pages 9, 10 and the Export page pin ontology-backed values onto the
    same dict that have no widget here on purpose.  ``_save_state``
    replaced the dict wholesale, so Back-navigating through this page
    dropped every one of them and the run exported without the T*_ref
    it was sliced at or the checkpoint its curves came from.
    """

    #: Full-URI keys other pages pin.  Deliberately not GUI-annotated in
    #: the ontology, so they never appear in this page's form.
    TSTAR = f"{DYN_NS}hasSurfaceTstarRef"
    CHECKPOINT = f"{DYN_NS}hasForwardCheckpoint"
    EVAL_POINTS = f"{DYN_NS}hasForwardEvalPoints"
    WINDOW = f"{DYN_NS}hasStressDropFraction"

    @pytest.fixture
    def saving_page(self, page, fresh_state, monkeypatch):
        """Page ready to ``_save_state`` with a form that owns one field."""
        fresh_state.material_uri = "dyn:SomeMaterial"
        page._mfg_method_list = QListWidget()
        monkeypatch.setattr(
            page, "_query_batches_for_material", lambda uri: [],
        )
        page._metric_gate = None
        page._assessment_gate = None

        page._calib_config_form = MagicMock()
        # The form renders exactly one property; everything else on the
        # payload belongs to another page.
        page._calib_config_form.form_fields = {self.WINDOW: MagicMock()}
        page._calib_config_builder = MagicMock()
        return page

    def test_pins_from_later_pages_survive(self, saving_page, fresh_state):
        fresh_state.calibration_config_form_data = {
            self.WINDOW: 0.1,
            self.TSTAR: 0.042,
            self.CHECKPOINT: "final",
            self.EVAL_POINTS: 400,
        }
        saving_page._calib_config_builder.get_form_data.return_value = {
            self.WINDOW: 0.2,
        }

        saving_page._save_state()

        assert fresh_state.calibration_config_form_data == {
            self.WINDOW: 0.2,          # form is authoritative for what it owns
            self.TSTAR: 0.042,         # …and only for that
            self.CHECKPOINT: "final",
            self.EVAL_POINTS: 400,
        }

    def test_a_cleared_form_field_is_not_resurrected(
        self, saving_page, fresh_state,
    ):
        """The reason this is not a plain ``dict.update``.

        ``extract_form_data`` omits empty fields rather than reporting
        them as ``None``, so merging on absence would restore the value
        the user just deleted.
        """
        fresh_state.calibration_config_form_data = {
            self.WINDOW: 0.1,
            self.TSTAR: 0.042,
        }
        saving_page._calib_config_builder.get_form_data.return_value = {}

        saving_page._save_state()

        assert self.WINDOW not in fresh_state.calibration_config_form_data
        assert fresh_state.calibration_config_form_data == {self.TSTAR: 0.042}

    def test_no_previous_payload_stores_the_form_alone(
        self, saving_page, fresh_state,
    ):
        assert fresh_state.calibration_config_form_data is None
        saving_page._calib_config_builder.get_form_data.return_value = {
            self.WINDOW: 0.3,
        }

        saving_page._save_state()

        assert fresh_state.calibration_config_form_data == {self.WINDOW: 0.3}

    def test_pins_survive_when_the_form_was_never_built(
        self, saving_page, fresh_state,
    ):
        """``build_form`` raised, so ``_calib_config_form`` stayed ``None``.

        The page cannot read a form it does not have, so the shared
        payload must come through untouched rather than be replaced.
        (A built form always carries ``form_fields`` — both builders
        validate the form-widget contract — so "form without
        ``form_fields``" is not a reachable case any more.)
        """
        saving_page._calib_config_form = None
        fresh_state.calibration_config_form_data = {
            self.WINDOW: 0.1, self.TSTAR: 0.042,
        }

        saving_page._save_state()

        saving_page._calib_config_builder.get_form_data.assert_not_called()
        assert fresh_state.calibration_config_form_data == {
            self.WINDOW: 0.1, self.TSTAR: 0.042,
        }

    def test_round_trip_through_the_page_is_idempotent(
        self, saving_page, fresh_state,
    ):
        """Back-and-forward twice must not erode the payload."""
        fresh_state.calibration_config_form_data = {
            self.WINDOW: 0.1, self.TSTAR: 0.042, self.CHECKPOINT: "best_data",
        }
        saving_page._calib_config_builder.get_form_data.return_value = {
            self.WINDOW: 0.1,
        }

        saving_page._save_state()
        first = dict(fresh_state.calibration_config_form_data)
        saving_page._save_state()

        assert fresh_state.calibration_config_form_data == first
        assert first[self.TSTAR] == 0.042
        assert first[self.CHECKPOINT] == "best_data"


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_returns_false_when_no_material(self, page, fresh_state, monkeypatch):
        assert fresh_state.material_uri is None
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        assert page.validatePage() is False
        assert len(warnings) == 1
        # Title is the documented "No Material" string.
        assert warnings[0][0] == "No Material"

    def test_returns_true_and_saves_when_material_set(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.material_uri = "dyn:SomeMaterial"
        saved: list = []
        monkeypatch.setattr(
            page, "_save_state", lambda: saved.append("saved"),
        )
        assert page.validatePage() is True
        # _save_state ran exactly once.
        assert saved == ["saved"]


# ============================================================================
# cleanupPage — Back-navigation save
# ============================================================================

class TestCleanupPage:

    def test_delegates_to_save_state(self, page, monkeypatch):
        # Back navigation must save state too — otherwise the user
        # loses partial input.
        called: list = []
        monkeypatch.setattr(
            page, "_save_state", lambda: called.append("save"),
        )
        page.cleanupPage()
        assert called == ["save"]


# ============================================================================
# _on_material_changed
# ============================================================================

class TestOnMaterialChanged:

    def test_uri_none_clears_methods_and_bounds(self, page, monkeypatch):
        # The "— Select Material —" placeholder has currentData=None;
        # picking it clears the dependent widgets without touching state.
        page._material_combo = QComboBox()
        page._material_combo.addItem("— Select Material —", None)
        page._mfg_method_list = QListWidget()
        page._mfg_method_list.addItem(QListWidgetItem("stale"))
        cleared: list = []
        monkeypatch.setattr(
            page, "_clear_bounds", lambda: cleared.append("cleared"),
        )
        page._on_material_changed(0)
        assert page._mfg_method_list.count() == 0
        assert cleared == ["cleared"]

    def test_valid_uri_updates_state_and_triggers_downstream(
        self, page, fresh_state, monkeypatch,
    ):
        page._material_combo = QComboBox()
        page._material_combo.addItem("Al6061", "dyn:Al6061")
        page._material_combo.setCurrentIndex(0)

        populated: list = []
        bounds_updated: list = []
        monkeypatch.setattr(
            page, "_populate_manufacturing_methods",
            lambda uri: populated.append(uri),
        )
        monkeypatch.setattr(
            page, "_update_bounds_display",
            lambda uri: bounds_updated.append(uri),
        )

        page._on_material_changed(0)

        assert fresh_state.material_uri == "dyn:Al6061"
        assert fresh_state.material_name == "Al6061"
        assert populated == ["dyn:Al6061"]
        assert bounds_updated == ["dyn:Al6061"]


# ============================================================================
# Specimen-batch filter — checklist, intersection, validation
# ============================================================================

def _checklist(entries: list[tuple[str, str, bool]]) -> QListWidget:
    """Build a checkable list of ``(label, uri, checked)`` rows."""
    widget = QListWidget()
    for label, uri, checked in entries:
        item = QListWidgetItem(label)
        item.setData(Qt.ItemDataRole.UserRole, uri)
        item.setFlags(
            Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
        )
        item.setCheckState(
            Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        )
        widget.addItem(item)
    return widget


_BATCHES = [
    {"uri": "dyn:Batch1", "label": "B1",
     "methods": [{"uri": "dyn:MethodA", "label": "A"}]},
    {"uri": "dyn:Batch2", "label": "B2",
     "methods": [{"uri": "dyn:MethodB", "label": "B"}]},
    {"uri": "dyn:Batch3", "label": "B3",
     "methods": [{"uri": "dyn:MethodA", "label": "A"},
                 {"uri": "dyn:MethodB", "label": "B"}]},
]


@pytest.fixture
def batch_page(page, monkeypatch):
    """Page with the batch roster stubbed and both checklists present."""
    monkeypatch.setattr(
        page, "_query_batches_for_material", lambda uri: _BATCHES,
    )
    page._mfg_method_list = _checklist([
        ("A", "dyn:MethodA", False), ("B", "dyn:MethodB", False),
    ])
    page._batch_list = QListWidget()
    return page


class TestGetSelectedBatchUris:

    def test_none_widget_returns_empty(self, page):
        assert page._batch_list is None
        assert page._get_selected_batch_uris() == []

    def test_reads_checked_rows_only(self, page):
        page._batch_list = _checklist([
            ("B1", "dyn:Batch1", True),
            ("B2", "dyn:Batch2", False),
            ("B3", "dyn:Batch3", True),
        ])
        assert page._get_selected_batch_uris() == ["dyn:Batch1", "dyn:Batch3"]

    def test_skips_rows_without_uri(self, page):
        page._batch_list = _checklist([("No batches found", None, True)])
        assert page._get_selected_batch_uris() == []


class TestResolveBatchFilter:
    """AND semantics: each control narrows, empty control = no constraint."""

    def test_neither_filter_returns_none(self, batch_page):
        assert batch_page._resolve_batch_filter("dyn:Mat", [], []) is None

    def test_methods_only_uses_method_derived_batches(self, batch_page):
        result = batch_page._resolve_batch_filter("dyn:Mat", ["dyn:MethodA"], [])
        assert set(result) == {"dyn:Batch1", "dyn:Batch3"}

    def test_batches_only_uses_checked_batches(self, batch_page):
        result = batch_page._resolve_batch_filter(
            "dyn:Mat", [], ["dyn:Batch2", "dyn:Batch1"],
        )
        assert result == ["dyn:Batch1", "dyn:Batch2"]  # sorted

    def test_both_filters_intersect(self, batch_page):
        # MethodA -> {Batch1, Batch3}; checked {Batch3, Batch2} -> {Batch3}.
        result = batch_page._resolve_batch_filter(
            "dyn:Mat", ["dyn:MethodA"], ["dyn:Batch3", "dyn:Batch2"],
        )
        assert result == ["dyn:Batch3"]

    def test_contradiction_returns_empty_list_not_none(self, batch_page):
        # Distinct from None on purpose: None means "no constraint" and
        # would widen to every batch at the loader.  validatePage blocks
        # on the empty list instead.
        result = batch_page._resolve_batch_filter(
            "dyn:Mat", ["dyn:MethodA"], ["dyn:Batch2"],
        )
        assert result == []


class TestPopulateBatches:

    def test_lists_every_batch_without_a_method_filter(self, batch_page):
        batch_page._populate_batches("dyn:Mat")
        labels = [
            batch_page._batch_list.item(i).text()
            for i in range(batch_page._batch_list.count())
        ]
        assert labels == ["B1", "B2", "B3"]

    def test_narrows_to_the_checked_methods(self, batch_page):
        batch_page._mfg_method_list.item(0).setCheckState(Qt.CheckState.Checked)
        batch_page._populate_batches("dyn:Mat")
        uris = [
            batch_page._batch_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(batch_page._batch_list.count())
        ]
        assert uris == ["dyn:Batch1", "dyn:Batch3"]

    def test_preserves_checks_across_renarrowing(self, batch_page):
        batch_page._populate_batches("dyn:Mat")
        # User checks B3, then narrows to MethodA (which still allows B3).
        batch_page._batch_list.item(2).setCheckState(Qt.CheckState.Checked)
        batch_page._mfg_method_list.item(0).setCheckState(Qt.CheckState.Checked)
        batch_page._populate_batches("dyn:Mat")
        assert batch_page._get_selected_batch_uris() == ["dyn:Batch3"]

    def test_empty_roster_shows_disabled_placeholder(self, page, monkeypatch):
        monkeypatch.setattr(page, "_query_batches_for_material", lambda uri: [])
        page._mfg_method_list = _checklist([])
        page._batch_list = QListWidget()
        page._populate_batches("dyn:Mat")
        assert page._batch_list.count() == 1
        assert page._batch_list.item(0).flags() == Qt.ItemFlag.NoItemFlags


class TestBatchFilterSaveAndValidate:

    def test_save_state_stores_the_intersection(self, batch_page, fresh_state):
        fresh_state.material_uri = "dyn:Mat"
        batch_page._mfg_method_list.item(0).setCheckState(Qt.CheckState.Checked)
        batch_page._batch_list = _checklist([
            ("B1", "dyn:Batch1", False), ("B3", "dyn:Batch3", True),
        ])
        batch_page._metric_gate = None
        batch_page._assessment_gate = None
        batch_page._calib_config_builder = None
        batch_page._calib_config_form = None

        batch_page._save_state()

        assert fresh_state.selected_method_uris == ["dyn:MethodA"]
        assert fresh_state.batch_uris == ["dyn:Batch3"]

    def test_validate_blocks_on_contradictory_filters(
        self, batch_page, fresh_state, monkeypatch,
    ):
        fresh_state.material_uri = "dyn:Mat"
        batch_page._mfg_method_list.item(0).setCheckState(Qt.CheckState.Checked)
        batch_page._batch_list = _checklist([("B2", "dyn:Batch2", True)])
        batch_page._metric_gate = None
        batch_page._assessment_gate = None
        batch_page._calib_config_builder = None
        batch_page._calib_config_form = None
        warnings: list = []
        monkeypatch.setattr(
            batch_page, "show_warning",
            lambda title, msg: warnings.append(title),
        )

        assert batch_page.validatePage() is False
        assert warnings == ["No Batches Selected"]

    def test_validate_passes_with_no_filter_at_all(
        self, batch_page, fresh_state, monkeypatch,
    ):
        fresh_state.material_uri = "dyn:Mat"
        batch_page._metric_gate = None
        batch_page._assessment_gate = None
        batch_page._calib_config_builder = None
        batch_page._calib_config_form = None
        monkeypatch.setattr(
            batch_page, "show_warning",
            lambda title, msg: pytest.fail(f"unexpected warning: {title}"),
        )

        assert batch_page.validatePage() is True
        assert fresh_state.batch_uris is None


class TestRestoreBatchChecklist:

    def test_restores_checks_from_state(self, batch_page, fresh_state):
        fresh_state.material_uri = "dyn:Mat"
        fresh_state.batch_uris = ["dyn:Batch3"]
        batch_page._material_combo = QComboBox()
        batch_page._material_combo.addItem("Mat", "dyn:Mat")
        batch_page._batch_list = _checklist([
            ("B1", "dyn:Batch1", False),
            ("B2", "dyn:Batch2", True),      # stale check must be cleared
            ("B3", "dyn:Batch3", False),
        ])

        batch_page._restore_state()

        assert batch_page._get_selected_batch_uris() == ["dyn:Batch3"]
