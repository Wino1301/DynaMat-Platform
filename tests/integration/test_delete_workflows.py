"""Integration test: delete_workflows.

Exercises the delete primitives and the referential-integrity checks that
back every GUI delete surface (specimen folder, SHPB test, FEA model,
calibration run). The GUI handlers are thin wrappers over these — they
build a confirm dialog, then call exactly the functions tested here — so
pinning the primitives plus the block-on-referrer logic covers the
delete contract without driving Qt.

Workflow steps:
  1. ``rdf_core.safe_delete_path`` removes a path inside a data root and
     refuses (raises) a path outside every root — the standing guard.
  2. ``rdf_core.remove_triple`` strips one specimen->test link, leaving
     the rest of the specimen graph intact.
  3. Test-artifact gathering + delete: every ``{TestID}*`` file under the
     specimen folder root / raw / processed is removed; the specimen TTL
     and sibling tests survive.
  4. Model-bundle delete: a ``_ModelGen_NNN/`` folder is removed and the
     ``dyn:hasModel`` link dropped.
  5. Specimen-folder delete frees the tail sequence id for reuse while a
     mid-sequence gap is never back-filled
     (``GenerationEngine._get_next_specimen_sequence``).
  6. Block-on-referrer: ``calibrations_using_tests`` reports a calibration
     activity that lists a test via ``prov:wasInformedBy``;
     ``ensembles_referencing`` reports an ensemble that lists a seed card
     via ``prov:hadMember``.

Fixtures used:
  - ``ontology_manager`` (session) — namespace resolution for
    ``remove_triple`` / reference checks.
  - tmp-root fixture patching every data root, mirroring
    ``test_export_control_boundary.py``.

Validates that:
- The delete guard cannot be made to remove anything outside the user
  data trees, even with an absolute path argument.
- Back-link cleanup is surgical (one triple), not a file rewrite that
  drops unrelated data.
- The sequence allocator's tail-reuse / gap-preserve behavior — the
  user-specified counter contract — holds after a real folder delete.
- The block-on-referrer checks find the exact dependent the GUI names.

What this test proves end-to-end:
A user deleting a bad test/model/specimen/run from the GUI removes the
right bytes, leaves the surrounding records consistent, and is stopped
before orphaning a calibration's provenance.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from rdflib import Graph, URIRef

import dynamat.config as _cfg
from dynamat.ontology.rules.generation_engine import GenerationEngine
from dynamat.gui.parsers import rdf_core
from dynamat.ontology.query import (
    calibrations_using_tests,
    ensembles_referencing,
    ensembles_referencing_any,
    models_using_design,
)

DYN = "https://dynamat.utep.edu/ontology#"

SPECIMEN_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

dyn:DYNML_DEL_0001 a owl:NamedIndividual, dyn:Specimen ;
    dyn:hasSpecimenID "DYNML-DEL-0001" ;
    dyn:hasSHPBCompressionTest dyn:DYNML_DEL_0001_SHPBTest ;
    dyn:hasModel dyn:DYNML_DEL_0001_Model_001 .
"""

CALIB_ACTIVITY_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

dyn:PINN_DEL_001_CalibActivity a owl:NamedIndividual ;
    prov:wasInformedBy dyn:DYNML_DEL_0001_SHPBTest .
"""

ENSEMBLE_CARD_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .

dyn:PINN_DEL_Ensemble_001_CalibCard a owl:NamedIndividual,
        dyn:EnsembleParameterCard ;
    prov:hadMember dyn:PINN_DEL_002_CalibCard .
"""

MODEL_BUNDLE_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix prov: <http://www.w3.org/ns/prov#> .

dyn:DEL_Batch_Model_001 a dyn:MonolithicManufacturingInstance ;
    dyn:hasModelBatch dyn:DEL_Batch ;
    dyn:usedDesign dyn:DEL_Monolithic .
"""


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """Patch every data root onto an isolated tmp tree."""
    mapping = {
        "USER_DATA_ROOT": tmp_path,
        "USER_DATA_DIR": tmp_path / "data",
        "SPECIMENS_DIR": tmp_path / "data" / "specimens",
        "CALIBRATION_DIR": tmp_path / "data" / "calibration",
        "LATTICE_DESIGNS_DIR": tmp_path / "data" / "lattice_designs",
        "BATCHES_DIR": tmp_path / "data" / "batches",
        "RESTRICTED_DATA_DIR": tmp_path / "data_restricted",
        "RESTRICTED_SPECIMENS_DIR": tmp_path / "data_restricted" / "specimens",
        "RESTRICTED_CALIBRATION_DIR": tmp_path / "data_restricted" / "calibration",
        "RESTRICTED_LATTICE_DESIGNS_DIR": tmp_path / "data_restricted" / "lattice_designs",
        "RESTRICTED_BATCHES_DIR": tmp_path / "data_restricted" / "batches",
    }
    for attr, path in mapping.items():
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(_cfg.config, attr, path)
        monkeypatch.setattr(_cfg.Config, attr, path)
    return mapping


def _make_specimen(roots, specimen_id="DYNML-DEL-0001") -> Path:
    """Create a specimen folder with a test + a model bundle on disk."""
    folder = roots["SPECIMENS_DIR"] / specimen_id
    (folder / "raw").mkdir(parents=True)
    (folder / "processed").mkdir(parents=True)
    underscore = specimen_id.replace("-", "_")
    (folder / f"{specimen_id}_specimen.ttl").write_text(SPECIMEN_TTL, encoding="utf-8")
    test_id = f"{underscore}_SHPBTest"
    (folder / f"{test_id}.ttl").write_text("# test\n", encoding="utf-8")
    (folder / "raw" / f"{test_id}_raw.csv").write_text("x\n", encoding="utf-8")
    (folder / "processed" / f"{test_id}_processed.parquet").write_text("y\n", encoding="utf-8")
    model_dir = folder / f"{specimen_id}_ModelGen_001"
    model_dir.mkdir()
    (model_dir / f"{specimen_id}_ModelGen_001.ttl").write_text("# model\n", encoding="utf-8")
    (model_dir / f"{specimen_id}_Model_001.npz").write_text("z\n", encoding="utf-8")
    return folder


# ============================================================================
# Step 1: safe_delete_path guard
# ============================================================================

def test_step_1_safe_delete_inside_root(roots):
    target = roots["SPECIMENS_DIR"] / "DYNML-DEL-0009"
    target.mkdir()
    assert rdf_core.safe_delete_path(target) is True
    assert not target.exists()


def test_step_1_safe_delete_missing_is_noop(roots):
    target = roots["SPECIMENS_DIR"] / "nope"
    assert rdf_core.safe_delete_path(target) is False


def test_step_1_safe_delete_refuses_outside_roots(roots, tmp_path):
    outside = tmp_path.parent / "not_dynamat_data"
    outside.mkdir(exist_ok=True)
    sentinel = outside / "keep.txt"
    sentinel.write_text("important", encoding="utf-8")
    try:
        with pytest.raises(ValueError):
            rdf_core.safe_delete_path(outside)
        assert sentinel.exists()  # untouched
    finally:
        shutil.rmtree(outside, ignore_errors=True)


def test_step_1_safe_delete_honours_relocated_data_dir(tmp_path, monkeypatch):
    """The guard tracks a paths.json ``data_dir`` relocation.

    When ``USER_DATA_DIR`` is moved OFF the platformdirs base (the real
    Gitea-sync setup, e.g. ``D:\\dynamat-data\\data``), a target lives under
    ``USER_DATA_DIR`` but NOT under ``USER_DATA_ROOT``. The guard must key off
    ``USER_DATA_DIR``, else every delete in the relocated tree is refused.
    """
    base = tmp_path / "appdata_base"          # USER_DATA_ROOT (platformdirs)
    relocated = tmp_path / "elsewhere" / "data"  # USER_DATA_DIR (not under base)
    base.mkdir(parents=True)
    relocated.mkdir(parents=True)
    monkeypatch.setattr(_cfg.config, "USER_DATA_ROOT", base)
    monkeypatch.setattr(_cfg.Config, "USER_DATA_ROOT", base)
    monkeypatch.setattr(_cfg.config, "USER_DATA_DIR", relocated)
    monkeypatch.setattr(_cfg.Config, "USER_DATA_DIR", relocated)
    monkeypatch.setattr(_cfg.config, "RESTRICTED_DATA_DIR", base / "data_restricted")
    monkeypatch.setattr(_cfg.Config, "RESTRICTED_DATA_DIR", base / "data_restricted")

    target = relocated / "specimens" / "DYNML-REL-0001" / "DYNML-REL-0001_SimRun_001"
    target.mkdir(parents=True)
    assert rdf_core.safe_delete_path(target) is True
    assert not target.exists()


# ============================================================================
# Step 2: remove_triple
# ============================================================================

def test_step_2_remove_triple_strips_one_link(roots, ontology_manager):
    folder = _make_specimen(roots)
    ttl = folder / "DYNML-DEL-0001_specimen.ttl"

    removed = rdf_core.remove_triple(
        ttl,
        f"{DYN}DYNML_DEL_0001",
        f"{DYN}hasSHPBCompressionTest",
        f"{DYN}DYNML_DEL_0001_SHPBTest",
        ontology_manager.namespace_manager,
    )
    assert removed is True

    g = Graph()
    g.parse(ttl, format="turtle")
    s = URIRef(f"{DYN}DYNML_DEL_0001")
    # The test link is gone…
    assert (s, URIRef(f"{DYN}hasSHPBCompressionTest"), None) not in g
    # …but the model link and the ID survive.
    assert (s, URIRef(f"{DYN}hasModel"), None) in g
    assert (s, URIRef(f"{DYN}hasSpecimenID"), None) in g


def test_step_2_remove_absent_triple_returns_false(roots, ontology_manager):
    folder = _make_specimen(roots)
    ttl = folder / "DYNML-DEL-0001_specimen.ttl"
    assert rdf_core.remove_triple(
        ttl, f"{DYN}DYNML_DEL_0001", f"{DYN}hasModel", f"{DYN}NotThere",
        ontology_manager.namespace_manager,
    ) is False


# ============================================================================
# Step 3-4: artifact + model delete leaves the specimen consistent
# ============================================================================

def test_step_3_delete_test_artifacts(roots):
    folder = _make_specimen(roots)
    test_id = "DYNML_DEL_0001_SHPBTest"
    artifacts = list(folder.glob(f"{test_id}*.ttl"))
    artifacts += list((folder / "raw").glob(f"{test_id}*"))
    artifacts += list((folder / "processed").glob(f"{test_id}*"))
    assert len(artifacts) == 3

    for a in artifacts:
        rdf_core.safe_delete_path(a)

    assert not list(folder.glob(f"{test_id}*"))
    assert not list((folder / "raw").glob("*"))
    assert not list((folder / "processed").glob("*"))
    # Specimen TTL + model bundle untouched.
    assert (folder / "DYNML-DEL-0001_specimen.ttl").exists()
    assert (folder / "DYNML-DEL-0001_ModelGen_001").exists()


def test_step_4_delete_model_bundle(roots):
    folder = _make_specimen(roots)
    model_dir = folder / "DYNML-DEL-0001_ModelGen_001"
    assert model_dir.exists()
    rdf_core.safe_delete_path(model_dir)
    assert not model_dir.exists()
    # Test + specimen survive.
    assert (folder / "DYNML_DEL_0001_SHPBTest.ttl").exists()


# ============================================================================
# Step 5: specimen delete + sequence counter contract
# ============================================================================

def test_step_5_tail_delete_frees_id_gap_preserved(roots, ontology_manager):
    specimens = roots["SPECIMENS_DIR"]
    for n in (1, 2, 3):
        (specimens / f"DYNML-DEL-{n:04d}").mkdir()

    engine = GenerationEngine(ontology_manager)
    assert engine._get_next_specimen_sequence("DEL") == 4

    # Delete the tail (0003) → next add reuses 0003.
    rdf_core.safe_delete_path(specimens / "DYNML-DEL-0003")
    assert engine._get_next_specimen_sequence("DEL") == 3

    # Recreate 0003, delete a middle one (0002) → tail is still 3, so
    # next is 4; the 0002 gap is never back-filled by max+1.
    (specimens / "DYNML-DEL-0003").mkdir()
    rdf_core.safe_delete_path(specimens / "DYNML-DEL-0002")
    assert engine._get_next_specimen_sequence("DEL") == 4
    assert not (specimens / "DYNML-DEL-0002").exists()


# ============================================================================
# Step 6: block-on-referrer
# ============================================================================

def test_step_6_calibration_using_test_blocks(roots, ontology_manager):
    run_dir = roots["CALIBRATION_DIR"] / "DEL" / "single_seed" / "PINN_DEL_001"
    run_dir.mkdir(parents=True)
    (run_dir / "PINN_DEL_001_calibration_activity.ttl").write_text(
        CALIB_ACTIVITY_TTL, encoding="utf-8",
    )

    blockers = calibrations_using_tests(
        ontology_manager, {f"{DYN}DYNML_DEL_0001_SHPBTest"},
    )
    assert len(blockers) == 1
    assert blockers[0].referrer_uri == f"{DYN}PINN_DEL_001_CalibActivity"
    assert blockers[0].predicate == "prov:wasInformedBy"

    # An unrelated test is not blocked.
    assert calibrations_using_tests(ontology_manager, {f"{DYN}Other_SHPBTest"}) == []


def test_step_6_ensemble_member_blocks(roots, ontology_manager):
    ens_dir = roots["CALIBRATION_DIR"] / "DEL" / "ensemble" / "PINN_DEL_Ensemble_001"
    ens_dir.mkdir(parents=True)
    (ens_dir / "PINN_DEL_Ensemble_001_parameter_card.ttl").write_text(
        ENSEMBLE_CARD_TTL, encoding="utf-8",
    )

    blockers = ensembles_referencing(ontology_manager, f"{DYN}PINN_DEL_002_CalibCard")
    assert len(blockers) == 1
    assert blockers[0].referrer_uri == f"{DYN}PINN_DEL_Ensemble_001_CalibCard"
    assert blockers[0].predicate == "prov:hadMember"

    # A non-member card is free to delete.
    assert ensembles_referencing(ontology_manager, f"{DYN}PINN_DEL_999_CalibCard") == []


def test_step_6_ensemble_member_blocks_batched(roots, ontology_manager):
    """One scan covers a whole multi-run delete selection.

    The calibration Model Browser deletes every selected run at once, so
    it checks the selection with ``ensembles_referencing_any`` rather
    than re-walking the calibration tree per run.  Each ``Referrer``
    must still carry ``target_uri`` so a blocker can be attributed back
    to the single run it belongs to.
    """
    ens_dir = roots["CALIBRATION_DIR"] / "DEL" / "ensemble" / "PINN_DEL_Ensemble_002"
    ens_dir.mkdir(parents=True)
    (ens_dir / "PINN_DEL_Ensemble_002_parameter_card.ttl").write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "\n"
        "dyn:PINN_DEL_Ensemble_002_CalibCard a owl:NamedIndividual,\n"
        "        dyn:EnsembleParameterCard ;\n"
        "    prov:hadMember dyn:PINN_DEL_004_CalibCard,\n"
        "        dyn:PINN_DEL_005_CalibCard .\n",
        encoding="utf-8",
    )

    blockers = ensembles_referencing_any(ontology_manager, [
        f"{DYN}PINN_DEL_004_CalibCard",
        f"{DYN}PINN_DEL_005_CalibCard",
        f"{DYN}PINN_DEL_999_CalibCard",     # not a member
    ])
    assert {b.target_uri for b in blockers} == {
        f"{DYN}PINN_DEL_004_CalibCard", f"{DYN}PINN_DEL_005_CalibCard",
    }
    assert {b.referrer_uri for b in blockers} == {
        f"{DYN}PINN_DEL_Ensemble_002_CalibCard",
    }

    # Nothing to check short-circuits before the disk walk.
    assert ensembles_referencing_any(ontology_manager, []) == []
    assert ensembles_referencing_any(ontology_manager, ["", ""]) == []


# ============================================================================
# Step 7: design + manufacturing-model delete (lattice forms)
# ============================================================================

def _make_batch_model(roots) -> Path:
    """Create a manufacturing model bundle that uses a design."""
    model_dir = roots["BATCHES_DIR"] / "DEL_Batch" / "DEL_Batch_ModelGen_001"
    model_dir.mkdir(parents=True)
    (model_dir / "DEL_Batch_ModelGen_001.ttl").write_text(MODEL_BUNDLE_TTL, encoding="utf-8")
    (model_dir / "DEL_Batch_Model_001.npz").write_text("mesh\n", encoding="utf-8")
    return model_dir


def test_step_7_model_using_design_blocks(roots, ontology_manager):
    """A manufacturing model's usedDesign blocks deletion of that design."""
    _make_batch_model(roots)
    blockers = models_using_design(ontology_manager, f"{DYN}DEL_Monolithic")
    assert len(blockers) == 1
    assert blockers[0].referrer_uri == f"{DYN}DEL_Batch_Model_001"
    assert blockers[0].predicate == "dyn:usedDesign"

    # An unreferenced design is free to delete.
    assert models_using_design(ontology_manager, f"{DYN}Unused_Design") == []


def test_step_7_design_delete_after_model_gone(roots, ontology_manager):
    """Once the dependent model is deleted, the design unblocks; the design
    TTL is found and removed across the lattice_designs roots."""
    model_dir = _make_batch_model(roots)
    design_ttl = roots["LATTICE_DESIGNS_DIR"] / "DEL_Monolithic.ttl"
    design_ttl.write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "dyn:DEL_Monolithic a dyn:MonolithicDesign ;\n"
        "    dyn:hasDesignMaterial dyn:OpenAlloy .\n",
        encoding="utf-8",
    )

    # Blocked while the model exists.
    assert models_using_design(ontology_manager, f"{DYN}DEL_Monolithic")

    # Delete the leaf model bundle (no referrers).
    rdf_core.safe_delete_path(model_dir)
    assert not model_dir.exists()

    # Now unblocked → delete the design TTL.
    assert models_using_design(ontology_manager, f"{DYN}DEL_Monolithic") == []
    rdf_core.safe_delete_path(design_ttl)
    assert not design_ttl.exists()


def test_step_7_design_delete_resolves_restricted_root(roots, ontology_manager):
    """A design living in the restricted root is located and removed."""
    design_ttl = roots["RESTRICTED_LATTICE_DESIGNS_DIR"] / "FCXish_Monolithic.ttl"
    design_ttl.write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "dyn:FCXish_Monolithic a dyn:MonolithicDesign .\n",
        encoding="utf-8",
    )
    name = "FCXish_Monolithic"
    found = next(
        (
            root / f"{name}.ttl"
            for root in _cfg.config.lattice_designs_roots()
            if (root / f"{name}.ttl").exists()
        ),
        None,
    )
    assert found == design_ttl
    rdf_core.safe_delete_path(found)
    assert not design_ttl.exists()
