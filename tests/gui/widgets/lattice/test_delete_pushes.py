"""Deletes on the lattice surfaces reach the hub.

Validates that the design, manufacturing-model and FEA-model delete
handlers hand what they removed to ``push_saved_paths``, and that a
failed delete pushes nothing.  Until 2026-12-15 no delete surface did,
so a deletion stayed an uncommitted change until the app closed.

The handlers run on a stand-in ``self``: they read only a few
attributes, and the full widgets need the ontology form build.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QMessageBox

from dynamat.gui.parsers import rdf_core
from dynamat.gui.widgets.lattice import (
    design_form_widget,
    manufacturing_form_widget,
    specimen_fea_model_widget,
)

_DYN = "https://dynamat.utep.edu/ontology#"
_WINDOW = object()


@pytest.fixture(autouse=True)
def accept_dialogs(monkeypatch):
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: None)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes,
    )


@pytest.fixture
def design(monkeypatch, tmp_path):
    ttl = tmp_path / "Gyr_001.ttl"
    ttl.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        type(design_form_widget.app_config), "lattice_designs_roots",
        lambda *_a: [tmp_path],
    )
    monkeypatch.setattr("dynamat.ontology.query.models_using_design", lambda *_a: [])
    sub = SimpleNamespace(loaded_design_uri=lambda: f"{_DYN}Gyr_001", clear=lambda: None)
    stub = SimpleNamespace(
        _active_form=lambda: sub, main_window=_WINDOW, ontology_manager=MagicMock(),
        logger=MagicMock(), preview_edit=None, status_label=None,
    )
    return SimpleNamespace(
        module=design_form_widget, message="design: delete Gyr_001", paths=[ttl],
        run=lambda: design_form_widget.LatticeDesignFormWidget._on_delete(stub),
    )


@pytest.fixture
def manufacturing_model(tmp_path):
    folder = tmp_path / "Batch_ModelGen_001"
    folder.mkdir()
    sub = MagicMock(_loaded_bundle_path=folder / "Batch_ModelGen_001.ttl")
    stub = SimpleNamespace(
        tabs=MagicMock(currentIndex=lambda: 0), lattice_form=sub, monolithic_form=None,
        main_window=_WINDOW, ontology_manager=MagicMock(), logger=MagicMock(),
    )
    return SimpleNamespace(
        module=manufacturing_form_widget,
        message="manufacturing model: delete Batch_ModelGen_001", paths=[folder],
        run=lambda: manufacturing_form_widget.ManufacturingFormWidget._on_delete(stub),
    )


@pytest.fixture
def fea_model(monkeypatch, tmp_path):
    folder = tmp_path / "DYNML-X-0001_ModelGen_001"
    folder.mkdir()
    monkeypatch.setattr(rdf_core, "remove_triple", lambda *_a: True)
    stub = SimpleNamespace(
        _edit_target=SimpleNamespace(activity_folder=folder, model_uri=f"{_DYN}M_001"),
        _specimen_folder=tmp_path, _specimen_id="DYNML-X-0001",
        _specimen_uri=f"{_DYN}DYNML_X_0001", ontology_manager=MagicMock(),
        delete_model_btn=None, save_btn=None, _update_status=lambda _m: None,
        model_deleted=MagicMock(), _find_main_window=lambda: _WINDOW,
    )
    return SimpleNamespace(
        module=specimen_fea_model_widget,
        message="fea model: delete DYNML-X-0001_ModelGen_001",
        # The specimen TTL lost its dyn:hasModel link in the same delete.
        paths=[folder, tmp_path / "DYNML-X-0001_specimen.ttl"],
        run=lambda: specimen_fea_model_widget._FEASubForm._on_delete_model(stub),
    )


@pytest.fixture(params=["design", "manufacturing_model", "fea_model"])
def surface(request, monkeypatch):
    s = request.getfixturevalue(request.param)
    s.push = MagicMock()
    monkeypatch.setattr(s.module, "push_saved_paths", s.push)
    return s


def test_a_delete_is_pushed(surface, monkeypatch):
    deleted: list[Path] = []
    monkeypatch.setattr(rdf_core, "safe_delete_path", lambda p: deleted.append(p) or True)
    surface.run()
    assert deleted == surface.paths[:1]
    surface.push.assert_called_once_with(_WINDOW, surface.message, surface.paths)


def test_a_failed_delete_pushes_nothing(surface, monkeypatch):
    def _in_use(_path):
        raise OSError("in use by another process")

    monkeypatch.setattr(rdf_core, "safe_delete_path", _in_use)
    surface.run()
    surface.push.assert_not_called()
