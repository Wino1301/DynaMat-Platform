"""
Integration test: the specimen form keeps a loaded specimen's ID.

Decision E1 (2026-10-12, commit 736f3fa0): a generated specimen ID
follows its material (regenerated on a material change, cleared when the
batch or material is cleared), except while a record loads and when the
ID widget is locked.  ``DependencyManager._settle_generations`` and
``_action_generate`` skip a target for which
``widget_values.is_widget_read_only`` is true, and only
:class:`~dynamat.gui.widgets.forms.specimen_form.SpecimenFormWidget`
applies that lock (``_lock_specimen_id`` through
``SpecimenIDWidget.setReadOnly``) when it loads a saved specimen.  The
scenario baseline drives a bare ``OntologyFormBuilder`` form, which
never locks the ID, so this module drives the real page.

Workflow steps:
  1. Write one saved specimen record (``DYNML-SCNC-0003``, batch
     ``dyn:ScnBatch_AM``) into the isolated data tree.
  2. Build a real ``SpecimenFormWidget`` over the scenario ontology.
  3. Edit mode: load the record through ``load_existing_specimen`` (the
     selector dialog patched to return the index's data for it), clear
     its batch, change its material, and check the ID after each step.
  4. New specimen: on a fresh form, and on a form released from a load
     by ``new_specimen``, pick and change the material, then set and
     clear the batch, and check the ID regenerates and clears.

Ontology Terms
--------------
- ``dyn:hasSpecimenID`` -- the generated target (``gui:specimen_c001``).
- ``dyn:hasMaterial`` -- the generation input.
- ``dyn:hasSpecimenBatchID`` -- populates the material
  (``gui:specimen_c002``) and locks it while set.
- ``dyn:ScnAlloy`` (code ``SCNA``), ``dyn:ScnComposite`` (``SCNC``),
  ``dyn:ScnBatch_AM`` (material ``dyn:ScnComposite``) -- the synthetic
  catalog from ``rule_scenarios``.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.forms.specimen_form` -- the page under test
  (load / new-specimen paths, ID lock).
- :mod:`dynamat.gui.dependencies.dependency_manager` -- generation
  settlement and the locked-target exemption.
- :mod:`dynamat.gui.dependencies.widget_values` -- ``is_widget_read_only``.
- :mod:`dynamat.gui.widgets.base.specimen_id_widget` -- ``isReadOnly``.
- ``rule_scenarios`` -- the synthetic catalog and the seeded folders
  that fix the next sequence numbers.

Fixtures used:
  - ``scenario_data_tree`` / ``scenario_ontology_manager`` (scenarios
    conftest) -- every data root redirected to a module temp tree with
    the synthetic catalog; the real user data tree is never read.
  - ``qtbot`` (pytest-qt).

Validates that:
- A loaded specimen's ID is locked and survives clearing its batch and
  changing its material.
- On a new specimen the ID follows the material (regenerated on a
  change) and clears when the batch that supplied the material is
  cleared; ``new_specimen`` releases the lock a load applied.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PyQt6.QtWidgets import QComboBox, QMessageBox

from dynamat import config as _cfg
from dynamat.gui.widgets.base.entity_selector.entity_selector_dialog import (
    EntitySelectorDialog,
)
from dynamat.gui.widgets.base.specimen_id_widget import SpecimenIDWidget
from dynamat.gui.widgets.forms.specimen_form import SpecimenFormWidget

from rule_scenario_spec import expand

# The saved record: a composite specimen made from the AM batch.
_LOADED_ID = "DYNML-SCNC-0003"
_LOADED_URI = expand("dyn:DYNML_SCNC_0003")
_LOADED_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .

dyn:DYNML_SCNC_0003 a dyn:Specimen ;
    dyn:hasSpecimenID "DYNML-SCNC-0003" ;
    dyn:hasMaterial dyn:ScnComposite ;
    dyn:hasSpecimenBatchID dyn:ScnBatch_AM .
"""
# Next free numbers: SCNA after the seeded DYNML-SCNA-0012 (restricted
# root), SCNC after the record above.
_NEXT_SCNA_ID = "DYNML-SCNA-0013"
_NEXT_SCNC_ID = "DYNML-SCNC-0004"

_MATERIAL = expand("dyn:hasMaterial")
_BATCH = expand("dyn:hasSpecimenBatchID")
_SPECIMEN_ID = expand("dyn:hasSpecimenID")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="module", autouse=True)
def saved_record(scenario_data_tree: Path) -> Path:
    """Write the saved specimen into the isolated specimens root, once per module.

    Autouse so the next free SCNC number is the same for every test,
    whichever runs first.
    """
    folder = _cfg.Config.SPECIMENS_DIR / _LOADED_ID
    folder.mkdir()
    path = folder / f"{_LOADED_ID}_specimen.ttl"
    path.write_text(_LOADED_TTL, encoding="utf-8")
    return path


@pytest.fixture
def page(qtbot: Any, scenario_ontology_manager: Any, monkeypatch: pytest.MonkeyPatch) -> SpecimenFormWidget:
    """A real specimen page; an error or warning popup fails the test."""
    def _fail(_parent: Any, title: str, text: str, *a: Any, **kw: Any) -> None:
        raise AssertionError(f"{title}: {text}")

    monkeypatch.setattr(QMessageBox, "critical", _fail)
    monkeypatch.setattr(QMessageBox, "warning", _fail)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Yes,
    )
    widget = SpecimenFormWidget(scenario_ontology_manager)
    qtbot.addWidget(widget)
    assert widget.form_widget is not None, "the specimen form did not build"
    return widget


def _field(page: SpecimenFormWidget, uri: str) -> Any:
    return page.form_widget.form_fields[uri].widget


def _specimen_id(page: SpecimenFormWidget) -> SpecimenIDWidget:
    widget = _field(page, _SPECIMEN_ID)
    assert isinstance(widget, SpecimenIDWidget)
    return widget


def _pick(page: SpecimenFormWidget, uri: str, value: str) -> None:
    """Select *value* in a combo as a user would (the field must be editable)."""
    combo = _field(page, uri)
    assert isinstance(combo, QComboBox)
    assert combo.isEnabled() and not combo.isHidden(), f"{uri} is not editable"
    index = combo.findData(expand(value))
    assert index >= 0, f"{value} is not an option of {uri}"
    combo.setCurrentIndex(index)


def _clear(page: SpecimenFormWidget, uri: str) -> None:
    """Put a combo back on its "(Select...)" placeholder."""
    combo = _field(page, uri)
    assert isinstance(combo, QComboBox)
    assert combo.isEnabled() and not combo.isHidden(), f"{uri} is not editable"
    combo.setCurrentIndex(combo.findData(""))


def _load_saved_record(page: SpecimenFormWidget, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run "Load Existing Specimen" with the dialog returning the saved record."""
    data = page.instance_query_builder.load_full_instance_data(_LOADED_URI)
    assert data, "the saved record is not in the specimen index"
    data["uri"] = _LOADED_URI
    monkeypatch.setattr(EntitySelectorDialog, "select_entity", staticmethod(lambda **kw: data))
    page.load_existing_specimen()
    assert page.current_specimen_uri == _LOADED_URI


# ============================================================================
# Edit mode: the loaded ID is kept
# ============================================================================

class TestLoadedSpecimenKeepsItsId:

    def test_load_locks_the_stored_id(self, page, monkeypatch):
        _load_saved_record(page, monkeypatch)
        id_widget = _specimen_id(page)
        assert id_widget.getData() == _LOADED_ID
        assert id_widget.isReadOnly()
        assert _field(page, _MATERIAL).currentData() == expand("dyn:ScnComposite")

    def test_clearing_the_batch_keeps_the_id(self, page, monkeypatch):
        """Without the lock, E1 clears an ID whose batch (material) is cleared."""
        _load_saved_record(page, monkeypatch)
        _clear(page, _BATCH)
        assert _field(page, _MATERIAL).currentData() in ("", None)
        assert _specimen_id(page).getData() == _LOADED_ID

    def test_changing_the_material_keeps_the_id(self, page, monkeypatch):
        """Without the lock, the material change regenerates DYNML-SCNA-0013."""
        _load_saved_record(page, monkeypatch)
        _clear(page, _BATCH)                    # the batch locks the material
        _pick(page, _MATERIAL, "dyn:ScnAlloy")
        assert _specimen_id(page).getData() == _LOADED_ID
        _pick(page, _MATERIAL, "dyn:ScnComposite")
        assert _specimen_id(page).getData() == _LOADED_ID
        assert _specimen_id(page).isReadOnly()


# ============================================================================
# New specimen: the ID follows its material
# ============================================================================

class TestNewSpecimenIdFollowsItsMaterial:

    def _check_follows(self, page: SpecimenFormWidget) -> None:
        id_widget = _specimen_id(page)
        assert not id_widget.isReadOnly()
        assert id_widget.getData() == ""
        _pick(page, _MATERIAL, "dyn:ScnAlloy")
        assert id_widget.getData() == _NEXT_SCNA_ID
        _pick(page, _MATERIAL, "dyn:ScnComposite")
        assert id_widget.getData() == _NEXT_SCNC_ID
        _clear(page, _MATERIAL)
        assert id_widget.getData() == ""
        _pick(page, _BATCH, "dyn:ScnBatch_AM")
        assert _field(page, _MATERIAL).currentData() == expand("dyn:ScnComposite")
        assert id_widget.getData() == _NEXT_SCNC_ID
        _clear(page, _BATCH)
        assert id_widget.getData() == ""

    def test_fresh_form(self, page):
        self._check_follows(page)

    def test_new_specimen_after_a_load_releases_the_lock(self, page, monkeypatch):
        _load_saved_record(page, monkeypatch)
        page.new_specimen()
        assert page.current_specimen_uri is None
        self._check_follows(page)
