"""Tests for dynamat.gui.widgets.analysis.shpb.pages.specimen_selection_page.

``SpecimenSelectionPage`` is the SHPB wizard's pathway pivot: a specimen
row is a material test, an elastic row or "Start Elastic Calibration Test"
a bar-on-bar one.  The UI is not built here (``_NoUIPage``); the state is
the real :class:`SHPBAnalysisState`.

Validates that:
- Picking a specimen leaves elastic mode, after a new elastic test and
  after an elastic row alike, so Next offers the specimen's own test.
  Until 2026-12-08 ``state.is_elastic`` stayed set (``initializePage`` does
  not run on Back): the page loaded the specimen TTL as an elastic test
  ("No SHPBCompression instance found in TTL") and no specimen could be
  opened until the wizard was reset.
- "Delete Selected Test" takes a test's own files on a specimen row, never
  the specimen folder, and deletes a folder only for an elastic row.
- A delete hands the removed files, and the specimen TTL whose link it
  dropped, to the hub push; a failed delete pushes nothing.
- A new elastic test starts without an earlier pick's loaded test, resumes
  the one already under way, and clears the table selection.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from dynamat.gui.parsers import rdf_core
from dynamat.gui.widgets.analysis.shpb.constants import DYN_NS
from dynamat.gui.widgets.analysis.shpb.pages import specimen_selection_page
from dynamat.gui.widgets.analysis.shpb.pages.specimen_selection_page import (
    SpecimenSelectionPage,
)
from dynamat.gui.widgets.analysis.shpb.state.analysis_state import SHPBAnalysisState

_SPECIMEN_ID = "DYNML-AL7075T6-0018"
_SPECIMEN_URI = f"{DYN_NS}DYNML_AL7075T6_0018"
_TEST_URI = f"{_SPECIMEN_URI}_SHPBTest"
_ELASTIC_ID = "ELASTIC_SHPB_20261203_0001"


class _NoUIPage(SpecimenSelectionPage):
    """The page without its selector; ``wizard()`` is a stub."""

    def _setup_ui(self) -> None:
        return None

    def wizard(self):
        return self._wizard_stub


@pytest.fixture
def page(qtbot, ontology_manager, monkeypatch):
    p = _NoUIPage(state=SHPBAnalysisState(), ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    p._wizard_stub = MagicMock()
    p._entity_selector = MagicMock()
    p.warnings = []
    monkeypatch.setattr(p, "show_warning", lambda title, msg: p.warnings.append(title))
    return p


@pytest.fixture
def specimen_row(tmp_path) -> dict:
    """A specimen row as the selector emits it, its test on disk."""
    folder = tmp_path / _SPECIMEN_ID
    folder.mkdir()
    ttl = folder / f"{_SPECIMEN_ID}_specimen.ttl"
    ttl.write_text("", encoding="utf-8")
    (folder / "DYNML_AL7075T6_0018_SHPBTest.ttl").write_text("", encoding="utf-8")
    row = {
        "uri": _SPECIMEN_URI,
        "file_path": str(ttl),
        f"{DYN_NS}hasSpecimenID": _SPECIMEN_ID,
        f"{DYN_NS}hasSHPBCompressionTest": _TEST_URI,
    }
    # 10+ keys: complete metadata, so the page does not query for more.
    row.update({f"{DYN_NS}filler{i}": i for i in range(10)})
    return row


@pytest.fixture
def elastic_row(tmp_path) -> dict:
    folder = tmp_path / _ELASTIC_ID
    folder.mkdir()
    return {
        "uri": f"{DYN_NS}{_ELASTIC_ID}",
        "file_path": str(folder / f"{_ELASTIC_ID}.ttl"),
        f"{DYN_NS}hasTestID": _ELASTIC_ID,
        "_is_elastic": True,
    }


def _back_to_page(page) -> None:
    """What the wizard does when Back lands on this page."""
    page._reset_for_reentry()


# ============================================================================
# Leaving elastic mode
# ============================================================================

class TestSpecimenLeavesElasticMode:

    @pytest.fixture(params=["new elastic test", "elastic row"])
    def elastic_page(self, request, page, elastic_row):
        if request.param == "elastic row":
            page._on_selection_changed(elastic_row)
        else:
            page._start_elastic_test()
            _back_to_page(page)
        assert page.state.is_elastic
        return page

    def test_pick_clears_the_mode(self, elastic_page, specimen_row):
        elastic_page._on_selection_changed(specimen_row)
        assert elastic_page.state.is_elastic is False
        assert elastic_page.state.specimen_id == _SPECIMEN_ID

    def test_next_offers_the_specimens_own_test(self, elastic_page, specimen_row, monkeypatch):
        offered = []
        monkeypatch.setattr(elastic_page, "_offer_load_previous", lambda ref: offered.append(ref) or True)
        monkeypatch.setattr(elastic_page, "_offer_load_elastic_test",
                            lambda: pytest.fail("the specimen was offered as an elastic test"))
        elastic_page._on_selection_changed(specimen_row)
        assert elastic_page.validatePage() is True
        assert offered == [_TEST_URI]

    def test_delete_targets_the_test_not_the_specimen_folder(
        self, elastic_page, specimen_row, monkeypatch,
    ):
        asked = _record_delete(elastic_page, monkeypatch)
        monkeypatch.setattr(elastic_page, "_find_test_ttl",
                            lambda _uri: Path(specimen_row["file_path"]).parent / "DYNML_AL7075T6_0018_SHPBTest.ttl")
        elastic_page._on_selection_changed(specimen_row)
        elastic_page._delete_selected_test()
        assert [p.name for p in asked] == ["DYNML_AL7075T6_0018_SHPBTest.ttl"]


def _record_delete(page, monkeypatch) -> list[Path]:
    """Collect the paths the confirm dialog lists; decline every delete."""
    asked: list[Path] = []
    monkeypatch.setattr("dynamat.ontology.query.calibrations_using_tests", lambda *_a: [])
    monkeypatch.setattr(page, "_confirm_test_delete", lambda _id, paths: bool(asked.extend(paths)))
    monkeypatch.setattr(page, "_do_delete", lambda *_a, **_k: pytest.fail("a declined delete ran"))
    return asked


class TestDeleteFolderOnlyForAnElasticRow:

    def test_elastic_row_deletes_its_folder(self, page, elastic_row, monkeypatch):
        asked = _record_delete(page, monkeypatch)
        page._on_selection_changed(elastic_row)
        page._delete_selected_test()
        assert [p.name for p in asked] == [_ELASTIC_ID]

    def test_a_row_not_marked_elastic_is_refused(self, page, specimen_row, monkeypatch):
        """Whatever the mode flag says, a specimen's folder is never the target."""
        asked = _record_delete(page, monkeypatch)
        page.state.is_elastic = True
        page.state.specimen_data = specimen_row
        page._delete_selected_test()
        assert asked == []
        assert page.warnings == ["No Test Selected"]


class TestDeleteIsPushed:

    @pytest.fixture
    def pushed(self, page, monkeypatch) -> list[tuple]:
        """Accept the delete, remove nothing, record the push."""
        calls: list[tuple] = []
        monkeypatch.setattr("dynamat.ontology.query.calibrations_using_tests", lambda *_a: [])
        monkeypatch.setattr(page, "_confirm_test_delete", lambda *_a: True)
        monkeypatch.setattr(rdf_core, "safe_delete_path", lambda _p: True)
        monkeypatch.setattr(rdf_core, "remove_triple", lambda *_a: True)
        monkeypatch.setattr(specimen_selection_page.QMessageBox, "information", lambda *_a: None)
        monkeypatch.setattr(
            specimen_selection_page, "push_saved_paths",
            lambda window, message, paths: calls.append((window, message, [p.name for p in paths])),
        )
        return calls

    @pytest.fixture
    def picked_test(self, page, specimen_row, monkeypatch):
        folder = Path(specimen_row["file_path"]).parent
        (folder / "raw").mkdir()
        (folder / "raw" / "DYNML_AL7075T6_0018_SHPBTest_raw.csv").write_text("", encoding="utf-8")
        monkeypatch.setattr(page, "_find_test_ttl",
                            lambda _uri: folder / "DYNML_AL7075T6_0018_SHPBTest.ttl")
        page._on_selection_changed(specimen_row)

    def test_specimen_test(self, page, picked_test, pushed):
        page._delete_selected_test()
        assert pushed == [(
            page._wizard_stub.main_window,
            "shpb test: delete DYNML_AL7075T6_0018_SHPBTest",
            ["DYNML_AL7075T6_0018_SHPBTest.ttl",
             "DYNML_AL7075T6_0018_SHPBTest_raw.csv",
             f"{_SPECIMEN_ID}_specimen.ttl"],
        )]

    def test_elastic_test(self, page, elastic_row, pushed):
        page._on_selection_changed(elastic_row)
        page._delete_selected_test()
        assert pushed == [(
            page._wizard_stub.main_window, f"shpb test: delete {_ELASTIC_ID}", [_ELASTIC_ID],
        )]

    def test_a_failed_delete_pushes_nothing(self, page, picked_test, pushed, monkeypatch):
        def _in_use(_path):
            raise OSError("in use by another process")

        monkeypatch.setattr(rdf_core, "safe_delete_path", _in_use)
        page._delete_selected_test()
        assert pushed == []
        assert page.warnings == ["Delete Failed"]


# ============================================================================
# Starting a new elastic test
# ============================================================================

class TestStartElasticTest:

    def test_drops_an_earlier_loaded_test(self, page, specimen_row, tmp_path):
        page._on_selection_changed(specimen_row)
        page.state.raw_df = pd.DataFrame({"t": [0.0]})
        page.state.test_id = "DYNML_AL7075T6_0018_SHPBTest"
        page.state.loaded_test_ttl = tmp_path / "loaded.ttl"
        page.state.page_graphs = {"raw_data": object()}
        page._start_elastic_test()
        state = page.state
        assert state.is_elastic and state._loaded_from_previous
        assert (state.raw_df, state.test_id, state.loaded_test_ttl, state.page_graphs) == (None, None, None, {})

    def test_resumes_the_one_under_way(self, page):
        page._start_elastic_test()
        raw = page.state.raw_df = pd.DataFrame({"t": [0.0]})
        _back_to_page(page)
        page._start_elastic_test()
        assert page.state.raw_df is raw

    def test_clears_the_table_selection_and_advances(self, page):
        """A row left highlighted emits nothing when clicked again."""
        page._start_elastic_test()
        page._entity_selector.clear_selection.assert_called_once_with()
        page._wizard_stub.next.assert_called_once_with()
