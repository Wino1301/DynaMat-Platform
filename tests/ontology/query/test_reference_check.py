"""Tests for the delete guards in :mod:`reference_check` over the shared index.

The end-to-end block-on-referrer behaviour (a guard names the exact
dependent, an unrelated URI is free) is pinned in
``tests/integration/test_delete_workflows.py``.  This file pins what the
guards gained from :class:`ReferenceIndex`: they look up through the
manager's shared per-root-set index instead of parsing the tree on every
call, and they still see files written with no writer signal.

Validates that:
- the calibration guards (``calibrations_using_tests``,
  ``ensembles_referencing``, ``ensembles_referencing_any``) share one
  index over ``config.calibration_roots()``, so a second guard call on
  an unchanged tree parses nothing;
- a run written after the first guard call (a headless runner or a sync
  pull: ``disk_reload_count`` untouched) blocks on the next call, and a
  run folder deleted from disk stops blocking;
- ``models_using_design`` covers both batch roots and both specimen
  roots, restricted ones included;
- prefixed and full target URIs resolve to the same answer, and the
  guards short-circuit on empty input.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import dynamat.config as _cfg
from dynamat.ontology.query import (
    Referrer,
    calibrations_using_tests,
    ensembles_referencing,
    ensembles_referencing_any,
    models_using_design,
)
from dynamat.ontology.query import reference_index

DYN = "https://dynamat.utep.edu/ontology#"

_PREFIXES = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix prov: <http://www.w3.org/ns/prov#> .\n\n"
)


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """Patch the calibration / batch / specimen roots onto a tmp tree."""
    mapping = {
        "SPECIMENS_DIR": tmp_path / "data" / "specimens",
        "CALIBRATION_DIR": tmp_path / "data" / "calibration",
        "BATCHES_DIR": tmp_path / "data" / "batches",
        "RESTRICTED_SPECIMENS_DIR": tmp_path / "data_restricted" / "specimens",
        "RESTRICTED_CALIBRATION_DIR": tmp_path / "data_restricted" / "calibration",
        "RESTRICTED_BATCHES_DIR": tmp_path / "data_restricted" / "batches",
    }
    for attr, path in mapping.items():
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(_cfg.config, attr, path)
        monkeypatch.setattr(_cfg.Config, attr, path)
    return mapping


def _write(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_PREFIXES + body, encoding="utf-8")
    return path


def _calibration_index(ontology_manager):
    return ontology_manager.get_reference_index(_cfg.config.calibration_roots())


class TestCalibrationGuards:

    def test_referrer_is_the_index_class(self):
        """One ``Referrer`` class, whichever path it is imported from."""
        assert Referrer is reference_index.Referrer

    def test_guards_share_one_index(self, roots, ontology_manager):
        _write(
            roots["CALIBRATION_DIR"] / "RC" / "single_seed" / "RC_001" / "activity.ttl",
            "dyn:RC_001_Activity prov:used dyn:RC_Test_A .\n",
        )
        _write(
            roots["RESTRICTED_CALIBRATION_DIR"] / "RC" / "ensemble" / "RC_E1" / "card.ttl",
            "dyn:RC_E1_CalibCard prov:hadMember dyn:RC_001_CalibCard .\n",
        )

        assert len(calibrations_using_tests(ontology_manager, {"dyn:RC_Test_A"})) == 1
        index = _calibration_index(ontology_manager)
        assert index.refresh().files_parsed == 0  # the guard already parsed both

        # The ensemble guard answers from the same index: nothing re-parsed.
        found = ensembles_referencing(ontology_manager, "dyn:RC_001_CalibCard")
        assert [r.referrer_uri for r in found] == [f"{DYN}RC_E1_CalibCard"]
        assert index.refresh().files_parsed == 0

    def test_both_links_to_a_test_block(self, roots, ontology_manager):
        """A run is informed by its tests; one written before 2026-12-19 uses them."""
        runs = roots["CALIBRATION_DIR"] / "RC" / "single_seed"
        _write(runs / "RC_010" / "activity.ttl",
               "dyn:RC_010_Activity prov:used dyn:RC_Test_B .\n")
        _write(runs / "RC_011" / "activity.ttl",
               "dyn:RC_011_Activity prov:wasInformedBy dyn:RC_Test_B .\n")
        found = calibrations_using_tests(ontology_manager, {"dyn:RC_Test_B"})
        assert {(r.referrer_uri, r.predicate) for r in found} == {
            (f"{DYN}RC_010_Activity", "prov:used"),
            (f"{DYN}RC_011_Activity", "prov:wasInformedBy"),
        }

    def test_headless_write_seen_without_bump(self, roots, ontology_manager):
        before = ontology_manager.disk_reload_count
        assert ensembles_referencing_any(ontology_manager, ["dyn:RC_002_CalibCard"]) == []

        # Written behind the manager's back, as the ensemble runner does.
        run = roots["CALIBRATION_DIR"] / "RC" / "ensemble" / "RC_E2"
        _write(run / "card.ttl", "dyn:RC_E2_CalibCard prov:hadMember dyn:RC_002_CalibCard .\n")
        assert ontology_manager.disk_reload_count == before

        found = ensembles_referencing_any(
            ontology_manager, [f"{DYN}RC_002_CalibCard", "dyn:RC_003_CalibCard"],
        )
        assert [(r.referrer_uri, r.target_uri) for r in found] == [
            (f"{DYN}RC_E2_CalibCard", f"{DYN}RC_002_CalibCard"),
        ]

        # Deleting the ensemble folder releases the member.
        shutil.rmtree(run)
        assert ensembles_referencing(ontology_manager, "dyn:RC_002_CalibCard") == []

    def test_empty_input_short_circuits(self, roots, ontology_manager):
        assert calibrations_using_tests(ontology_manager, set()) == []
        assert calibrations_using_tests(ontology_manager, {""}) == []
        assert ensembles_referencing(ontology_manager, "") == []
        assert ensembles_referencing_any(ontology_manager, []) == []


class TestDesignGuard:

    def test_covers_batch_and_specimen_roots(self, roots, ontology_manager):
        body = "dyn:{name} dyn:usedDesign dyn:RC_Design .\n"
        _write(roots["BATCHES_DIR"] / "B" / "m.ttl", body.format(name="Batch_Model"))
        _write(
            roots["RESTRICTED_BATCHES_DIR"] / "B" / "m.ttl",
            body.format(name="Restricted_Batch_Model"),
        )
        _write(roots["SPECIMENS_DIR"] / "S" / "m.ttl", body.format(name="Specimen_Model"))
        _write(
            roots["RESTRICTED_SPECIMENS_DIR"] / "S" / "m.ttl",
            body.format(name="Restricted_Specimen_Model"),
        )

        found = models_using_design(ontology_manager, "dyn:RC_Design")
        assert {r.referrer_uri for r in found} == {
            f"{DYN}Batch_Model", f"{DYN}Restricted_Batch_Model",
            f"{DYN}Specimen_Model", f"{DYN}Restricted_Specimen_Model",
        }
        assert {r.predicate for r in found} == {"dyn:usedDesign"}
        assert models_using_design(ontology_manager, "") == []
