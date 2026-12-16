"""Unit tests for dynamat.gui.widgets.forms.specimen_form.

``SpecimenFormWidget`` is the top-level "New / Edit Specimen" form
(1022 L). Tests focus on the tractable surface:

- Pure-logic helpers (``_extract_specimen_id``,
  ``_compute_specimen_output_path``).
- Construction layout (toolbar action list, status bar, signals).
- Confirmation flows (``new_specimen`` / ``load_existing_specimen``)
  with the modal popups + dialog patched.
- Accessor exception-swallow behaviour (``get_form_data``,
  ``is_form_modified``, ``get_form_complexity_analysis``,
  ``get_statistics``).
- Contested-ID renumber (``_resolve_contested_id``) with the reconcile
  functions stubbed.
- Layout helpers (``_clear_content_layout``,
  ``_show_error_form``).

- ``save_specimen`` provenance stamps with the writer stubbed: a new
  form overwriting an existing ID gets fresh creation stamps, an edit
  of a loaded specimen keeps the stored ones, and a save with no
  active user is refused before the writer runs.

The real ``save_specimen`` / ``add_fea_model`` write path
(InstanceWriter + SHACL + file IO) is deferred to a future
integration pass.

Tests use:
- A ``_NoFormPage`` subclass that overrides ``_create_specimen_form``
  to a no-op so the real ontology-form build doesn't run on every
  test (the form builder + ontology metadata is exercised by other
  test files).
- ``monkeypatch`` on ``config.SPECIMENS_DIR`` -> ``tmp_path`` so we
  never touch production user-data.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QComboBox, QLabel, QMessageBox, QToolBar

from dynamat.gui.widgets.forms import specimen_form as specimen_form_module
from dynamat.gui.widgets.forms.specimen_form import SpecimenFormWidget


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Lightweight subclass that skips the heavy form build
# ============================================================================

class _NoFormPage(SpecimenFormWidget):
    """Skip ``_create_specimen_form`` so the ontology metadata pass +
    form_builder.build_form don't run on every test. UI scaffolding
    (toolbar / status bar) still builds normally."""

    def _create_specimen_form(self) -> None:
        return None


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def specimens_tmp(monkeypatch, tmp_path):
    """Patch config.SPECIMENS_DIR to an isolated tmp directory."""
    from dynamat import config as _cfg
    monkeypatch.setattr(_cfg.config, "SPECIMENS_DIR", tmp_path / "specimens")
    monkeypatch.setattr(_cfg.Config, "SPECIMENS_DIR", tmp_path / "specimens")
    return tmp_path / "specimens"


@pytest.fixture
def silence_messagebox(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: None)
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **kw: QMessageBox.StandardButton.Yes,
    )


@pytest.fixture
def widget(qtbot, specimens_tmp, ontology_manager, silence_messagebox):
    w = _NoFormPage(ontology_manager)
    qtbot.addWidget(w)
    return w


# ============================================================================
# Delete
# ============================================================================

def test_delete_pushes_the_removed_folder(widget, specimens_tmp, monkeypatch):
    from dynamat.gui.parsers import rdf_core

    folder = specimens_tmp / "DYNML-SS316-9999"
    folder.mkdir(parents=True)
    widget.current_specimen_uri = f"{_DYN}DYNML_SS316_9999"
    widget.form_builder = MagicMock(get_form_data=lambda _w: {})
    monkeypatch.setattr("dynamat.ontology.query.calibrations_using_tests", lambda *_a: [])
    monkeypatch.setattr(rdf_core, "safe_delete_path", lambda _p: True)
    push = MagicMock()
    monkeypatch.setattr(specimen_form_module, "push_saved_paths", push)
    widget.delete_specimen()
    push.assert_called_once_with(
        widget.main_window, "specimen: delete DYNML-SS316-9999", [folder],
    )


# ============================================================================
# Pure helpers — _extract_specimen_id
# ============================================================================

class TestExtractSpecimenId:

    def test_full_uri_key(self, widget):
        assert widget._extract_specimen_id(
            {_DYN + "hasSpecimenID": "DYNML-SS316-0001"},
        ) == "DYNML-SS316-0001"

    def test_prefixed_key(self, widget):
        assert widget._extract_specimen_id(
            {"dyn:hasSpecimenID": "DYNML-SS316-0001"},
        ) == "DYNML-SS316-0001"

    def test_bare_local_name_key(self, widget):
        assert widget._extract_specimen_id(
            {"hasSpecimenID": "DYNML-SS316-0001"},
        ) == "DYNML-SS316-0001"

    def test_priority_full_uri_over_prefixed(self, widget):
        # When both forms are present, full URI wins (it's first in the
        # candidate list)
        result = widget._extract_specimen_id({
            _DYN + "hasSpecimenID": "FULL",
            "dyn:hasSpecimenID": "PREFIXED",
        })
        assert result == "FULL"

    def test_substring_fallback_for_unknown_keys(self, widget):
        # No exact-match key but the dict contains a "SpecimenID" key
        result = widget._extract_specimen_id({"someSpecimenIDfield": "X-1"})
        assert result == "X-1"

    def test_substring_match_is_case_insensitive(self, widget):
        result = widget._extract_specimen_id({"my_specimenid": "X-2"})
        assert result == "X-2"

    def test_strips_whitespace(self, widget):
        result = widget._extract_specimen_id({"hasSpecimenID": "  DYNML-X-1  "})
        assert result == "DYNML-X-1"

    def test_empty_form_returns_none(self, widget):
        assert widget._extract_specimen_id({}) is None

    def test_empty_value_returns_none(self, widget):
        assert widget._extract_specimen_id({"hasSpecimenID": ""}) is None

    def test_none_value_returns_none(self, widget):
        assert widget._extract_specimen_id({"hasSpecimenID": None}) is None


# ============================================================================
# Pure helpers — _compute_specimen_output_path
# ============================================================================

class TestComputeSpecimenOutputPath:

    def test_returns_none_when_id_missing(self, widget):
        assert widget._compute_specimen_output_path({}) is None

    def test_normal_id_path_layout(self, widget, specimens_tmp):
        path = widget._compute_specimen_output_path(
            {"hasSpecimenID": "DYNML-SS316-0001"},
        )
        assert path is not None
        # <SPECIMENS_DIR>/<id>/<id>_specimen.ttl
        assert path.parent.parent == specimens_tmp
        assert path.parent.name == "DYNML-SS316-0001"
        assert path.name == "DYNML-SS316-0001_specimen.ttl"

    def test_spaces_normalised_to_dashes(self, widget, specimens_tmp):
        path = widget._compute_specimen_output_path(
            {"hasSpecimenID": "DYNML SS316 0001"},
        )
        assert path.parent.name == "DYNML-SS316-0001"

    def test_underscores_normalised_to_dashes(self, widget, specimens_tmp):
        path = widget._compute_specimen_output_path(
            {"hasSpecimenID": "DYNML_SS316_0001"},
        )
        assert path.parent.name == "DYNML-SS316-0001"

    def test_does_not_create_directory(self, widget, specimens_tmp):
        path = widget._compute_specimen_output_path(
            {"hasSpecimenID": "DYNML-X-9999"},
        )
        # The leaf directory must NOT exist yet — created only after
        # validation passes per the documented contract.
        assert not path.parent.exists()


# ============================================================================
# Construction + layout
# ============================================================================

class TestConstruction:

    def test_ontology_manager_attached(self, widget, ontology_manager):
        assert widget.ontology_manager is ontology_manager

    def test_qudt_manager_loaded(self, widget):
        # Lazy load happens in __init__
        assert widget.qudt_manager is not None

    def test_signals_exposed(self, widget):
        for name in (
            "specimen_saved", "specimen_loaded",
            "validation_error", "form_changed",
        ):
            assert hasattr(widget, name)

    def test_initial_state(self, widget):
        assert widget.current_specimen_uri is None
        assert widget.is_modified is False
        # form_widget is None because _NoFormPage skipped build
        assert widget.form_widget is None

    def test_toolbar_actions_present(self, widget):
        toolbars = widget.findChildren(QToolBar)
        assert len(toolbars) >= 1
        action_texts = [a.text() for tb in toolbars for a in tb.actions()
                        if a.text()]
        # Four documented toolbar actions.  "Add FEA Model" lived
        # here through 2026-05-26; authoring moved to the dedicated
        # Model Designer activity (Specimen FEA Model tab).
        for expected in ("New", "Load Existing", "Validate", "Save"):
            assert expected in action_texts
        assert "Add FEA Model" not in action_texts

    def test_status_bar_built(self, widget):
        assert widget.status_label is not None
        assert widget.progress_bar is not None

    def test_progress_bar_hidden_by_default(self, widget):
        assert widget.progress_bar.isHidden() is True

    def test_specimens_dir_created_when_missing(self, widget, specimens_tmp):
        # __init__ logs a warning + mkdir(parents=True, exist_ok=True)
        assert specimens_tmp.exists()


# ============================================================================
# new_specimen — confirmation flow
# ============================================================================

class TestNewSpecimen:

    def test_no_modified_calls_form_builder_clear(self, widget, monkeypatch):
        widget.is_modified = False
        # A built form with no fields: every build_form result carries
        # form_fields (the form-widget contract), which the lock helpers read.
        widget.form_widget = SimpleNamespace(form_fields={})
        widget.form_builder = MagicMock()
        widget.form_builder.get_form_data.return_value = {}
        widget.new_specimen()
        widget.form_builder.clear_form.assert_called_once()

    def test_modified_with_yes_proceeds(self, widget, monkeypatch):
        widget.is_modified = True
        widget.form_widget = SimpleNamespace(form_fields={})
        widget.form_builder = MagicMock()
        widget.form_builder.get_form_data.return_value = {}
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: QMessageBox.StandardButton.Yes,
        )
        widget.new_specimen()
        widget.form_builder.clear_form.assert_called_once()

    def test_modified_with_no_aborts(self, widget, monkeypatch):
        widget.is_modified = True
        widget.form_widget = SimpleNamespace(form_fields={})
        widget.form_builder = MagicMock()
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: QMessageBox.StandardButton.No,
        )
        widget.new_specimen()
        widget.form_builder.clear_form.assert_not_called()

    def test_resets_state_after_success(self, widget):
        widget.is_modified = True
        widget.current_specimen_uri = _DYN + "OldSpec"
        widget.form_widget = SimpleNamespace(form_fields={})
        widget.form_builder = MagicMock()
        widget.form_builder.get_form_data.return_value = {"key": "value"}
        widget.new_specimen()
        assert widget.is_modified is False
        assert widget.current_specimen_uri is None
        assert widget.original_data == {"key": "value"}


# ============================================================================
# load_existing_specimen — confirmation + dialog routing
# ============================================================================

class TestLoadExistingSpecimen:

    def test_modified_with_no_aborts(self, widget, monkeypatch):
        widget.is_modified = True
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: QMessageBox.StandardButton.No,
        )
        called: list = []
        from dynamat.gui.widgets.base import entity_selector as _es_pkg
        monkeypatch.setattr(
            _es_pkg.EntitySelectorDialog, "select_entity",
            staticmethod(lambda *a, **kw: called.append("called")),
        )
        widget.load_existing_specimen()
        # Aborted -> dialog never opened
        assert called == []

    def test_dialog_returns_none_no_load(self, widget, monkeypatch):
        widget.is_modified = False
        from dynamat.gui.widgets.base import entity_selector as _es_pkg
        monkeypatch.setattr(
            _es_pkg.EntitySelectorDialog, "select_entity",
            staticmethod(lambda *a, **kw: None),
        )
        # Spy load_specimen_data
        widget.load_specimen_data = MagicMock()
        widget.load_existing_specimen()
        widget.load_specimen_data.assert_not_called()

    def test_dialog_returns_data_routes_to_load(self, widget, monkeypatch):
        widget.is_modified = False
        from dynamat.gui.widgets.base import entity_selector as _es_pkg
        payload = {
            "uri": _DYN + "DYNML_SS316_0001",
            _DYN + "hasSpecimenID": "DYNML-SS316-0001",
        }
        monkeypatch.setattr(
            _es_pkg.EntitySelectorDialog, "select_entity",
            staticmethod(lambda *a, **kw: payload),
        )
        widget.load_specimen_data = MagicMock()
        widget.load_existing_specimen()
        widget.load_specimen_data.assert_called_once_with(payload)
        assert widget.current_specimen_uri == _DYN + "DYNML_SS316_0001"


# ============================================================================
# Accessor exception-swallow behaviour
# ============================================================================

class TestAccessorExceptionSwallow:

    def test_get_form_data_returns_empty_on_failure(self, widget):
        widget.form_builder = MagicMock()
        widget.form_builder.get_form_data.side_effect = RuntimeError("boom")
        assert widget.get_form_data() == {}

    def test_is_form_modified_returns_false_on_failure(self, widget):
        widget.form_builder = MagicMock()
        widget.form_builder.is_form_modified.side_effect = RuntimeError("boom")
        assert widget.is_form_modified() is False

    def test_get_form_complexity_analysis_returns_empty_on_failure(self, widget):
        widget.form_builder = MagicMock()
        widget.form_builder.analyze_form_complexity.side_effect = RuntimeError("boom")
        assert widget.get_form_complexity_analysis() == {}

    def test_get_statistics_returns_empty_on_failure(self, widget):
        widget.form_builder = MagicMock()
        widget.form_builder.get_statistics.side_effect = RuntimeError("boom")
        assert widget.get_statistics() == {}

    def test_get_statistics_shape_on_success(self, widget):
        widget.form_builder = MagicMock()
        widget.form_builder.get_statistics.return_value = {"counter": 7}
        widget.form_builder.is_form_modified.return_value = True
        widget.form_widget = object()
        widget.current_specimen_uri = _DYN + "X"
        stats = widget.get_statistics()
        assert stats["form_builder_stats"] == {"counter": 7}
        assert stats["current_specimen_uri"] == _DYN + "X"
        assert stats["is_modified"] is True
        assert stats["form_created"] is True


# ============================================================================
# Layout helpers
# ============================================================================

class TestLayoutHelpers:

    def test_clear_content_layout(self, widget):
        # Add a sentinel widget to the content layout
        sentinel = QLabel("sentinel")
        widget.content_layout.addWidget(sentinel)
        assert widget.content_layout.count() >= 1
        widget._clear_content_layout()
        assert widget.content_layout.count() == 0

    def test_show_error_form_inserts_red_label(self, widget):
        widget._show_error_form("Test error")
        # After _show_error_form, content_layout has exactly the error label
        assert widget.content_layout.count() == 1
        item = widget.content_layout.itemAt(0).widget()
        assert isinstance(item, QLabel)
        assert "Test error" in item.text()
        assert "red" in item.styleSheet()


# ============================================================================
# validate_form
# ============================================================================

class TestValidateForm:

    def test_no_errors_emits_pass(self, widget, monkeypatch):
        widget.form_builder = MagicMock()
        widget.form_builder.validate_form.return_value = {}
        # Spy info popup
        calls: list = []
        monkeypatch.setattr(
            QMessageBox, "information",
            lambda *a, **kw: calls.append(a),
        )
        widget.validate_form()
        assert len(calls) == 1
        assert "passed" in widget.status_label.text().lower()

    def test_errors_emit_validation_error_signal(self, widget, qtbot, monkeypatch):
        widget.form_builder = MagicMock()
        widget.form_builder.validate_form.return_value = {
            "dyn:hasSpecimenID": ["Required field"],
        }
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: None)
        with qtbot.waitSignal(widget.validation_error, timeout=1000) as blocker:
            widget.validate_form()
        assert "Required field" in blocker.args[0]


# ============================================================================
# Read-only lock on TestHistory / GeometryModels groups
# ============================================================================

class TestReadOnlyLockOnLoad:
    """``load_specimen_data`` must lock the TestHistory + GeometryModels
    groups (test records and model bundles are owned by other writers);
    ``new_specimen`` must release the lock so a fresh form is editable."""

    def _stub_form(self, widget, *, group_widgets):
        """Wire a minimal ``form_widget`` carrying a ``form_fields`` map
        keyed by URI with ``widget`` + ``group_name`` + ``property_metadata``
        attributes — enough for ``_set_group_read_only`` to dispatch.

        ``group_widgets`` is ``{group_name: [(uri, widget, is_read_only), ...]}``.
        """
        fields: dict[str, SimpleNamespace] = {}
        for grp, entries in group_widgets.items():
            for uri, w, ro in entries:
                fields[uri] = SimpleNamespace(
                    widget=w,
                    group_name=grp,
                    property_metadata=SimpleNamespace(is_read_only=ro),
                )
        widget.form_widget = SimpleNamespace(form_fields=fields)

    def test_load_locks_test_history_and_geometry_models(self, widget):
        from PyQt6.QtWidgets import QLineEdit
        sample_test = QLineEdit()
        sample_model = QLineEdit()
        sample_other = QLineEdit()
        self._stub_form(widget, group_widgets={
            "TestHistory": [(_DYN + "hasSHPBCompressionTest", sample_test, False)],
            "GeometryModels": [(_DYN + "hasModel", sample_model, True)],
            "Identification": [(_DYN + "hasSpecimenID", sample_other, False)],
        })
        widget.form_builder = MagicMock()
        widget.form_builder.set_form_data.return_value = True

        widget.load_specimen_data({_DYN + "hasSpecimenID": "DYNML-X-1"})

        assert sample_test.isReadOnly() is True
        assert sample_model.isReadOnly() is True
        # Outside the locked groups stays editable.
        assert sample_other.isReadOnly() is False

    def test_new_specimen_releases_lock_but_keeps_ontology_locked(self, widget):
        from PyQt6.QtWidgets import QLineEdit
        sample_test = QLineEdit()
        sample_model = QLineEdit()
        # Pre-lock both as load would.
        sample_test.setReadOnly(True)
        sample_model.setReadOnly(True)
        self._stub_form(widget, group_widgets={
            "TestHistory": [(_DYN + "hasSHPBCompressionTest", sample_test, False)],
            # hasModel carries gui:isReadOnly true in the ontology, so
            # property_metadata.is_read_only is True — it must STAY locked.
            "GeometryModels": [(_DYN + "hasModel", sample_model, True)],
        })
        widget.form_builder = MagicMock()
        widget.form_builder.get_form_data.return_value = {}

        widget.new_specimen()

        # TestHistory unlocks for a fresh form.
        assert sample_test.isReadOnly() is False
        # hasModel stays locked — ontology pins it.
        assert sample_model.isReadOnly() is True

    def test_combo_falls_back_to_focus_policy(self, widget):
        from PyQt6.QtCore import Qt
        combo = QComboBox()
        combo.addItems(["a", "b"])
        combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._stub_form(widget, group_widgets={
            "TestHistory": [(_DYN + "hasSHPBCompressionTest", combo, False)],
        })
        widget.form_builder = MagicMock()
        widget.form_builder.set_form_data.return_value = True

        widget.load_specimen_data({})

        assert combo.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert combo.isEditable() is False


# ============================================================================
# Contested-ID resolution helper (reconcile layer)
# ============================================================================

class TestResolveContestedId:
    """`_resolve_contested_id` renumbers through :mod:`dynamat.sync.reconcile`.

    The reconcile functions are imported inside the method, so they are
    patched on the module the import reads (``dynamat.sync.reconcile``).
    The real ``rewrite_referrers`` would walk the configured calibration
    and batch roots, which may be the live data tree, so both are stubbed.
    """

    def test_accepted_renumber_reaches_reconcile_and_reclaims(
        self, widget, monkeypatch, tmp_path,
    ):
        import dynamat.sync.reconcile as reconcile

        old_folder = tmp_path / "specimens" / "DYNML-ZZUNIQUE-0001"
        new_folder = tmp_path / "specimens" / "DYNML-ZZUNIQUE-0002"
        calls: dict[str, Any] = {}

        def _rename(folder, old_id, new_id):
            calls["rename"] = (folder, old_id, new_id)
            return new_folder

        def _rewrite(old_id, new_id, roots, *, skip_dir=None):
            calls["rewrite"] = (old_id, new_id, skip_dir)
            return []

        monkeypatch.setattr(reconcile, "rename_specimen", _rename)
        monkeypatch.setattr(reconcile, "rewrite_referrers", _rewrite)
        monkeypatch.setattr(
            specimen_form_module, "next_free_specimen_id",
            lambda code: "DYNML-ZZUNIQUE-0002",
        )
        reclaims: list[tuple[str, Path]] = []
        monkeypatch.setattr(
            widget, "_attempt_id_claim",
            lambda sid, folder: reclaims.append((sid, folder)),
        )
        widget._pending_claim = ("DYNML-ZZUNIQUE-0001", old_folder)

        widget._resolve_contested_id()

        assert calls["rename"] == (
            old_folder, "DYNML-ZZUNIQUE-0001", "DYNML-ZZUNIQUE-0002",
        )
        assert calls["rewrite"] == (
            "DYNML-ZZUNIQUE-0001", "DYNML-ZZUNIQUE-0002", new_folder,
        )
        assert widget.current_specimen_uri == _DYN + "DYNML_ZZUNIQUE_0002"
        assert reclaims == [("DYNML-ZZUNIQUE-0002", new_folder)]


# ============================================================================
# save_specimen — the form calls the headless save service
# ============================================================================

_SAVE_ID = "DYNML-ZZUNIQUE-0001"
_NEW_USER = _DYN + "User_New"
_STORED_TTL = f"""\
@prefix dyn: <{_DYN}> .

dyn:DYNML_ZZUNIQUE_0001 a dyn:Specimen ;
    dyn:hasSpecimenID "{_SAVE_ID}" .
"""


@pytest.fixture
def save_harness(widget, monkeypatch, tmp_path):
    """``widget`` wired so ``save_specimen`` runs with the service stubbed.

    Form validation and data are stubbed, the output path is a tmp file,
    :func:`dynamat.services.specimens.save_specimen` (imported by the form
    as ``save_specimen_record``) records its call and reports a written
    record, and the hub claim / push are no-ops.  The stamps themselves
    are the service's (``tests/services``); here the form's part is
    pinned: which mode, overwrite and claim it asks for.  Returns
    ``(widget, output_path, calls)``; the active user is ``_NEW_USER``.
    """
    from dynamat.gui.widgets.forms import specimen_form as mod
    from dynamat.services.specimens import SaveResult

    out = tmp_path / "bundle" / f"{_SAVE_ID}_specimen.ttl"
    calls: list[dict[str, Any]] = []

    def _service(values, user, **kw):
        calls.append({"values": dict(values), "user": user, **kw})
        return SaveResult(
            specimen_id=_SAVE_ID, mode=kw["mode"], dry_run=kw["dry_run"], written=True,
            ttl_path=out, folder=out.parent, values=dict(values),
            gate=SimpleNamespace(has_any_issues=lambda: False, conforms=True, violations=[]),
        )

    widget.main_window = SimpleNamespace(get_current_user=lambda: _NEW_USER)
    monkeypatch.setattr(widget.form_builder, "validate_form", lambda form: [])
    monkeypatch.setattr(
        widget.form_builder, "get_form_data",
        lambda form: {_DYN + "hasSpecimenID": _SAVE_ID},
    )
    monkeypatch.setattr(widget, "_compute_specimen_output_path", lambda data: out)
    monkeypatch.setattr(mod, "save_specimen_record", _service)
    monkeypatch.setattr(widget, "_attempt_id_claim", lambda *a: None)
    monkeypatch.setattr(mod, "push_saved_paths", lambda *a, **kw: None)
    # Confirm the overwrite prompt (the shared fixture answers None).
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda *a, **kw: QMessageBox.StandardButton.Yes,
    )
    return widget, out, calls


class TestSaveSpecimenThroughService:
    """New-vs-edit follows the form mode, not the file (commit 9468e3b3)."""

    def test_new_form_overwriting_existing_id_is_a_create(self, save_harness):
        """A new form saved over an existing ID (overwrite confirmed) is a
        fresh record: a create with overwrite, so it gets fresh creation
        stamps rather than the replaced record's."""
        widget, out, calls = save_harness
        out.parent.mkdir(parents=True)
        out.write_text(_STORED_TTL, encoding="utf-8")
        assert widget.current_specimen_uri is None

        widget.save_specimen()

        assert len(calls) == 1
        call = calls[0]
        assert (call["mode"], call["overwrite"], call["dry_run"], call["claim"]) == (
            "create", True, False, False)
        assert call["user"] == _NEW_USER
        assert call["values"] == {_DYN + "hasSpecimenID": _SAVE_ID}
        assert widget.current_specimen_uri == _DYN + "DYNML_ZZUNIQUE_0001"

    def test_edit_of_loaded_specimen_is_an_update(self, save_harness):
        widget, out, calls = save_harness
        out.parent.mkdir(parents=True)
        out.write_text(_STORED_TTL, encoding="utf-8")
        widget.current_specimen_uri = _DYN + "DYNML_ZZUNIQUE_0001"

        widget.save_specimen()

        assert (calls[0]["mode"], calls[0]["overwrite"]) == ("update", False)

    def test_new_form_without_existing_file_is_a_plain_create(self, save_harness):
        widget, _, calls = save_harness

        widget.save_specimen()

        assert (calls[0]["mode"], calls[0]["overwrite"]) == ("create", False)

    def test_edit_whose_file_is_gone_is_saved_as_new(self, save_harness):
        widget, _, calls = save_harness
        widget.current_specimen_uri = _DYN + "DYNML_ZZUNIQUE_0001"

        widget.save_specimen()

        assert calls[0]["mode"] == "create"

    def test_declined_overwrite_does_not_call_the_service(self, save_harness, monkeypatch):
        widget, out, calls = save_harness
        out.parent.mkdir(parents=True)
        out.write_text(_STORED_TTL, encoding="utf-8")
        monkeypatch.setattr(
            QMessageBox, "warning", lambda *a, **kw: QMessageBox.StandardButton.No,
        )

        widget.save_specimen()

        assert calls == []

    def test_service_errors_are_shown_and_nothing_follows(self, save_harness, monkeypatch):
        from dynamat.gui.widgets.forms import specimen_form as mod
        from dynamat.services.specimens import SaveResult

        widget, _, _ = save_harness
        monkeypatch.setattr(mod, "save_specimen_record", lambda values, user, **kw: SaveResult(
            specimen_id=_SAVE_ID, mode="create", dry_run=False,
            errors=("dyn:hasOriginalCrossSection does not match",)))
        shown: list[tuple[str, str]] = []
        monkeypatch.setattr(QMessageBox, "critical",
                            lambda parent, title, text, *a, **kw: shown.append((title, text)))

        widget.save_specimen()

        assert shown and shown[0][0] == "Save Error"
        assert "hasOriginalCrossSection" in shown[0][1]
        assert widget.current_specimen_uri is None


class TestSaveSpecimenRequiresUser:
    """No active user -> warn and stop before anything is written.

    The save used to go ahead with every stamp skipped, so the record
    reached the writer without ``dyn:hasCreatedDate`` /
    ``dyn:hasAppVersion`` and SHACL reported them as a writer bug.
    """

    @pytest.mark.parametrize("main_window", [
        SimpleNamespace(get_current_user=lambda: None),
        None,
    ], ids=["no-user-selected", "no-main-window"])
    def test_save_blocked_without_user(self, save_harness, monkeypatch, main_window):
        widget, out, calls = save_harness
        widget.main_window = main_window
        warnings: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            lambda parent, title, *a, **kw: warnings.append(title),
        )

        widget.save_specimen()

        assert warnings == ["No Active User"]
        assert calls == []
        assert not out.parent.exists()
        assert widget.current_specimen_uri is None
