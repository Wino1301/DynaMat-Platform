"""Tests for the SHPB-sim runner.

The portable pieces — the ``*MAT`` strip, specimen-geometry read, and the
not-ready skip path of the orchestrator — are tested here. Deck assembly,
the LS-DYNA solve, and the binout post-process are workstation-gated
(``ansys`` + the solver) and exercised only in live runs.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from dynamat.mechanical.shpb.sim import runner as R
from dynamat.mechanical.shpb.sim.resolver import MeshCandidate


# ----------------------------------------------------------------------
# *MAT strip
# ----------------------------------------------------------------------

_MESH_WITH_MAT = """\
*KEYWORD
*PART
$#  title
part one
       1       1       1       0       0       0       0       0
*SECTION_SOLID
$#   secid    elform
       1       1
*MAT_ELASTIC
$#     mid              ro               e              pr
       1      7.9440e-06      1.9397e+02          0.3000
       2      7.9440e-06      1.9397e+02          0.3000
*NODE
$#   nid               x               y               z
       1        0.000000        0.000000        0.000000
*ELEMENT_SOLID
       1       1       1       2       3       4
*SET_SEGMENT
       1
*END
"""


class TestStripMaterials:

    def test_removes_mat_block(self):
        out = R.strip_materials_from_kfile(_MESH_WITH_MAT)
        assert "*MAT_ELASTIC" not in out
        # the *MAT data lines go too
        assert "1.9397e+02" not in out

    def test_preserves_other_keywords(self):
        out = R.strip_materials_from_kfile(_MESH_WITH_MAT)
        for kw in ("*NODE", "*ELEMENT_SOLID", "*SET_SEGMENT", "*PART",
                   "*SECTION_SOLID", "*END"):
            assert kw in out
        # node + element data survive
        assert "0.000000" in out

    def test_idempotent_on_material_free(self):
        material_free = R.strip_materials_from_kfile(_MESH_WITH_MAT)
        assert R.strip_materials_from_kfile(material_free) == material_free

    def test_handles_multiple_mat_blocks(self):
        text = (
            "*KEYWORD\n*MAT_ELASTIC\n1 2 3\n"
            "*NODE\n1 0 0 0\n"
            "*MAT_SIMPLIFIED_JOHNSON_COOK\n9 9 9\n"
            "*END\n"
        )
        out = R.strip_materials_from_kfile(text)
        assert "*MAT_ELASTIC" not in out
        assert "*MAT_SIMPLIFIED_JOHNSON_COOK" not in out
        assert "*NODE" in out and "1 0 0 0" in out

    def test_write_material_free_mesh(self, tmp_path):
        src = tmp_path / "mesh.k"
        src.write_text(_MESH_WITH_MAT, encoding="utf-8")
        dst = R.write_material_free_mesh(src, tmp_path / "out" / "mesh.k")
        assert dst.exists()
        assert "*MAT_ELASTIC" not in dst.read_text()


# ----------------------------------------------------------------------
# *PART EOSID stamp
# ----------------------------------------------------------------------

class TestSetPartEosIds:
    """Deviatoric-only materials (MAT_065) need their *PART to point at an
    EOS; the mesh exporter writes EOSID=0 because it has no material, so
    the deck assembler stamps it. Without it LS-DYNA aborts the input phase
    with *** Error 20386 and no binout is ever written.
    """

    def test_stamps_eosid_for_mapped_mid(self):
        out = R.set_part_eos_ids(_MESH_WITH_MAT, {1: 1})
        part = [ln for ln in out.splitlines() if ln.strip().startswith("1")][0]
        assert part.split() == ["1", "1", "1", "1", "0", "0", "0", "0"]

    def test_emits_i10_columns(self):
        # LS-DYNA reads *PART card 2 as 8I10. An 8-wide card with a
        # non-zero EOSID reads back as EOS ID 10 (fields 4 and 5 merge),
        # which the solver rejects with *** Error 10305.
        out = R.set_part_eos_ids(_MESH_WITH_MAT, {1: 1})
        stamped = [
            ln for ln in out.splitlines()
            if ln.strip().startswith("1") and len(ln.split()) == 8
        ][0]
        assert stamped == "         1         1         1         1" + "         0" * 4

    def test_unmapped_mid_untouched(self):
        assert R.set_part_eos_ids(_MESH_WITH_MAT, {7: 7}) == _MESH_WITH_MAT

    def test_empty_map_is_noop(self):
        assert R.set_part_eos_ids(_MESH_WITH_MAT, {}) == _MESH_WITH_MAT

    def test_idempotent(self):
        once = R.set_part_eos_ids(_MESH_WITH_MAT, {1: 1})
        assert R.set_part_eos_ids(once, {1: 1}) == once

    def test_ignores_data_outside_part_block(self):
        # The *ELEMENT_SOLID row also parses as all-integers; only cards
        # inside the *PART block may be rewritten.
        out = R.set_part_eos_ids(_MESH_WITH_MAT, {1: 1})
        assert "       1       1       1       2       3       4" in out
        # ...and *ELEMENT_SOLID keeps its own I8 layout.

    def test_free_format_card_reemitted_fixed_width(self):
        text = "*KEYWORD\n*PART\ntitle\n1 1 2 0\n*END\n"
        out = R.set_part_eos_ids(text, {2: 2})
        assert "         1         1         2         2" in out


# ----------------------------------------------------------------------
# Solver error termination
# ----------------------------------------------------------------------

# Trimmed from a real DYNML-SS316 ZA run that error-terminated at input
# phase (SimRun_007, 2026-08-27) -- the banner is letter-spaced.
_ERROR_LOG = """ expanding   memory to      107318 d    12976729 sensor_control for curve

 *** Error 20386 (STR+386)
     The part with ID 1, material ID 1, has a material type 65
     that requires an equation of state

 *** Error 20018 (STR+18)
     input phase completed with 1 fatal errors
     please check messag file

 E r r o r   t e r m i n a t i o n                             08/27/26 10:49:31
"""

_NORMAL_LOG = """ *** Warning 40000 something benign

 N o r m a l    t e r m i n a t i o n                          08/27/26 11:02:00
"""


class TestScanSolverOutput:

    def test_detects_error_termination(self):
        terminated, errors = R.scan_solver_output(_ERROR_LOG)
        assert terminated is True
        assert len(errors) == 2
        assert "20386" in errors[0]
        assert "requires an equation of state" in errors[0]

    def test_normal_termination_is_clean(self):
        terminated, errors = R.scan_solver_output(_NORMAL_LOG)
        assert terminated is False
        assert errors == []

    def test_deduplicates_repeated_diagnostics(self):
        terminated, errors = R.scan_solver_output(_ERROR_LOG + _ERROR_LOG)
        assert terminated is True
        assert len(errors) == 2


# The head of a real messag (DYNML-SS316-0039 SimRun_001, 2026-08-28), banner only.
_BANNER = """\
     |  LS-DYNA, A Program for Nonlinear Dynamic         |
     |  Analysis of Structures in Three Dimensions       |
     |  Version : smp d R14                              |
     |  Revision: R14.1.1-8-g2ef819c24f                  |
     |                                                   |
     |  Features enabled in this version:                |
     |    Shared Memory Parallel (SMP)                   |
     |  Platform   : WINDOWS X64 SSE2                    |
     |  OS Level   : Windows 10/11                       |
     |  Compiler   : Intel Fortran Compiler 19.0 SSE2    |
     |  Precision  : Double precision (I8R8)             |
"""


class TestSolverBanner:
    """H35: the run states the solver build, read from the banner LS-DYNA prints."""

    def test_reads_version_revision_precision(self):
        assert R.parse_solver_banner(_BANNER) == R.SolverBuild(
            "smp d R14", "R14.1.1-8-g2ef819c24f", "Double precision (I8R8)")

    def test_no_banner_is_none(self):
        assert R.parse_solver_banner(_NORMAL_LOG) is None

    def test_a_field_not_printed_is_none(self):
        text = "\n".join(line for line in _BANNER.splitlines() if "Precision" not in line)
        assert R.parse_solver_banner(text).precision is None

    def test_reads_the_first_log_that_prints_it(self, tmp_path):
        (tmp_path / "messag").write_text(_NORMAL_LOG, encoding="utf-8")
        (tmp_path / "d3hsp").write_text(_BANNER + _NORMAL_LOG, encoding="utf-8")
        assert R.read_solver_build(tmp_path).revision == "R14.1.1-8-g2ef819c24f"

    def test_no_logs_is_none(self, tmp_path):
        assert R.read_solver_build(tmp_path) is None

    def test_reads_only_the_head_of_a_log(self, tmp_path):
        (tmp_path / "d3hsp").write_text("x\n" * R._BANNER_LINES + _BANNER, encoding="utf-8")
        assert R.read_solver_build(tmp_path) is None


class TestCheckErrorTermination:

    def test_raises_with_solver_diagnostic(self, tmp_path):
        (tmp_path / "messag").write_text(_ERROR_LOG, encoding="utf-8")
        with pytest.raises(RuntimeError, match="20386"):
            R.check_error_termination(tmp_path)

    def test_silent_on_normal_termination(self, tmp_path):
        (tmp_path / "messag").write_text(_NORMAL_LOG, encoding="utf-8")
        R.check_error_termination(tmp_path)

    def test_silent_when_no_logs(self, tmp_path):
        R.check_error_termination(tmp_path)

    def test_falls_through_to_later_log(self, tmp_path):
        (tmp_path / "messag").write_text(_NORMAL_LOG, encoding="utf-8")
        (tmp_path / "lsrun.out.txt").write_text(_ERROR_LOG, encoding="utf-8")
        with pytest.raises(RuntimeError, match="lsrun.out.txt"):
            R.check_error_termination(tmp_path)


# ----------------------------------------------------------------------
# Specimen geometry
# ----------------------------------------------------------------------

_SPECIMEN_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
dyn:DYNML_A356_0001 dyn:hasMaterial dyn:A356 ;
    dyn:hasOriginalHeight [ a qudt:QuantityValue ; qudt:numericValue "6.5"^^xsd:double ] ;
    dyn:hasOriginalCrossSection [ a qudt:QuantityValue ; qudt:numericValue "126.68"^^xsd:double ] .
"""

_SPECIMEN_TTL_DIAMETER_ONLY = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
dyn:DYNML_A356_0002 dyn:hasMaterial dyn:A356 ;
    dyn:hasOriginalHeight [ a qudt:QuantityValue ; qudt:numericValue "6.5"^^xsd:double ] ;
    dyn:hasOriginalDiameter [ a qudt:QuantityValue ; qudt:numericValue "12.7"^^xsd:double ] .
"""


class TestSpecimenGeometry:

    def test_reads_height_and_area(self, tmp_path):
        (tmp_path / "x_specimen.ttl").write_text(_SPECIMEN_TTL, encoding="utf-8")
        h, a = R.specimen_geometry(tmp_path)
        assert h == pytest.approx(6.5)
        assert a == pytest.approx(126.68)

    def test_derives_area_from_diameter(self, tmp_path):
        (tmp_path / "x_specimen.ttl").write_text(
            _SPECIMEN_TTL_DIAMETER_ONLY, encoding="utf-8",
        )
        h, a = R.specimen_geometry(tmp_path)
        assert h == pytest.approx(6.5)
        assert a == pytest.approx(math.pi * 12.7 ** 2 / 4.0)

    def test_missing_ttl_returns_none(self, tmp_path):
        assert R.specimen_geometry(tmp_path) == (None, None)


# ----------------------------------------------------------------------
# Orchestration — not-ready skip path (no ansys / solver needed)
# ----------------------------------------------------------------------

class TestRunSpecimenSimulationSkip:

    def test_not_ready_skips(self, monkeypatch, tmp_path, ontology_manager):
        from dynamat import config as config_mod
        root = tmp_path / "specimens"
        root.mkdir()
        monkeypatch.setattr(
            config_mod.config, "resolve_specimen_dir", lambda sid: root / sid,
        )
        # No specimen folder on disk -> resolver blocks -> runner skips.
        out = R.run_specimen_simulation(ontology_manager, "DYNML-NOPE-0001")
        assert out.status == "Skipped"
        assert out.run_number is None
        assert out.ttl_path is None
        assert "folder not found" in out.message


class TestRunOperatorAndVersion:
    """A run records its operator and app version (review finding H8).

    Every stored SimRun activity lacked dyn:hasAppVersion because the
    batch runner widget passed ``Config.APP_VERSION`` (no such
    attribute, so ``None``); the runner now defaults to
    ``Config.VERSION``. The operator (dyn:hasUser + dyn:hasCreatedBy)
    is required and checked before the deck is assembled.
    """

    @staticmethod
    def _ready(monkeypatch, tmp_path):
        from types import SimpleNamespace

        resolved = SimpleNamespace(
            is_ready=True, issues=[], warnings=[],
            specimen_dir=tmp_path / "DYNML-X-0001",
            specimen_uri="dyn:DYNML_X_0001",
            mesh_model_uri="dyn:DYNML_X_0001_Model_001",
            mesh_kfile=None, mesh_file_uri=None,
            jc_card_uri=None, jc_card_digest=None, source_test_uri=None, processed_csv=None,
        )
        resolved.specimen_dir.mkdir()
        monkeypatch.setattr(
            R, "resolve_specimen_sim_inputs", lambda *a, **k: resolved,
        )
        return resolved

    def test_missing_operator_raises_before_the_deck(self, monkeypatch, tmp_path, ontology_manager):
        self._ready(monkeypatch, tmp_path)
        calls = []
        monkeypatch.setattr(R, "prepare_deck", lambda *a, **k: calls.append(a))
        with pytest.raises(ValueError, match="operator_uri"):
            R.run_specimen_simulation(ontology_manager, "DYNML-X-0001", solve=False)
        assert calls == []

    def test_run_batch_requires_operator_up_front(self, ontology_manager):
        with pytest.raises(ValueError, match="operator_uri"):
            R.run_batch(ontology_manager, ["DYNML-X-0001"])

    def test_app_version_defaults_to_config_version(self, monkeypatch, tmp_path, ontology_manager):
        from dynamat.config import Config
        from dynamat.gui.parsers import simulation_writer as W

        self._ready(monkeypatch, tmp_path)
        deck = tmp_path / "deck.k"
        deck.write_text("*KEYWORD\n*END\n", encoding="utf-8")
        monkeypatch.setattr(R, "prepare_deck", lambda *a, **k: (None, deck))
        captured = {}

        def _fake_write(om, record, **kwargs):
            captured["record"] = record
            from types import SimpleNamespace
            return SimpleNamespace(ttl_path=None)

        monkeypatch.setattr(W, "write_sim_run_bundle", _fake_write)
        monkeypatch.setattr("dynamat.ontology.kept_analyses.unkept_note",
                            lambda folder: f"replaced in {folder.name}")
        out = R.run_specimen_simulation(
            ontology_manager, "DYNML-X-0001", solve=False,
            operator_uri="dyn:User_Test",
        )
        # What the batch runner shows: the test was analysed again meanwhile.
        assert out.message.endswith("(SimRun_001). replaced in DYNML-X-0001_SimRun_001")
        rec = captured["record"]
        assert rec.app_version == Config.VERSION
        assert rec.code == Config.CODE  # the code the run is built with
        assert rec.operator_uri == "dyn:User_Test"
        assert rec.created_by_uri == "dyn:User_Test"
        assert (rec.solver_version, rec.solver_revision) == (None, None)  # no solve, no build

    @pytest.mark.parametrize("banner", [True, False])
    def test_a_solve_records_the_build_or_warns(self, monkeypatch, tmp_path, ontology_manager, banner):
        from dynamat.gui.parsers import simulation_writer as W

        resolved = self._ready(monkeypatch, tmp_path)
        deck = tmp_path / "deck.k"
        deck.write_text("*KEYWORD\n*END\n", encoding="utf-8")
        monkeypatch.setattr(R, "prepare_deck", lambda *a, **k: (None, deck))
        from dynamat.config import config as cfg
        monkeypatch.setattr(cfg, "lsdyna_exe", lambda: "lsdyna.exe")
        monkeypatch.setattr(cfg, "sim_cpu_affinity", lambda: None)
        run_dir = resolved.specimen_dir / W.simrun_local_name("DYNML-X-0001", 1)

        def _fake_solve(deck_path, **kwargs):
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "messag").write_text((_BANNER if banner else "") + _NORMAL_LOG, encoding="utf-8")

        monkeypatch.setattr(R, "solve_lsdyna", _fake_solve)
        monkeypatch.setattr(R, "postprocess_run", lambda *a, **k: None)
        captured = {}

        def _fake_write(om, record, **kwargs):
            captured["record"] = record
            from types import SimpleNamespace
            return SimpleNamespace(ttl_path=None)

        monkeypatch.setattr(W, "write_sim_run_bundle", _fake_write)
        monkeypatch.setattr("dynamat.ontology.kept_analyses.unkept_note", lambda folder: "")
        out = R.run_specimen_simulation(
            ontology_manager, "DYNML-X-0001", solve=True, operator_uri="dyn:User_Test",
        )
        rec = captured["record"]
        if banner:
            assert (rec.solver_version, rec.solver_revision, rec.solver_precision) == (
                "smp d R14", "R14.1.1-8-g2ef819c24f", "Double precision (I8R8)")
            assert not any("version banner" in w for w in out.warnings)
        else:
            assert rec.solver_revision is None
            assert any("version banner" in w for w in out.warnings)


class TestBuildRunPlan:
    """The (specimen, mesh) expansion behind run_batch."""

    @staticmethod
    def _cand(bundle: Path, source: str) -> MeshCandidate:
        return MeshCandidate(
            bundle=bundle, model_uri=None, source=source,
            has_sets=True, label=bundle.name,
        )

    def test_none_bundles_is_one_run_per_specimen(self):
        assert R._build_run_plan(None, ["S1", "S2"], None) == [("S1", None), ("S2", None)]

    def test_selected_batch_first_then_specimen_overrides(self, monkeypatch, tmp_path):
        b1 = tmp_path / "BATCH_X_ModelGen_001"
        b2 = tmp_path / "BATCH_X_ModelGen_002"
        ov = tmp_path / "S1_ModelGen_001"
        for d in (b1, b2, ov):
            d.mkdir()
        monkeypatch.setattr(
            R, "list_specimen_mesh_candidates",
            lambda om, sid: [
                self._cand(b1, "batch"), self._cand(b2, "batch"),
                self._cand(ov, "specimen"),
            ],
        )
        # Select only b1 among the batch variants; overrides always included.
        plan = R._build_run_plan(None, ["S1"], [b1])
        assert plan == [("S1", b1), ("S1", ov)]   # b2 dropped, batch before override

    def test_unselected_batch_variant_dropped(self, monkeypatch, tmp_path):
        b1 = tmp_path / "BATCH_X_ModelGen_001"
        b1.mkdir()
        monkeypatch.setattr(
            R, "list_specimen_mesh_candidates",
            lambda om, sid: [self._cand(b1, "batch")],
        )
        assert R._build_run_plan(None, ["S1"], []) == []
