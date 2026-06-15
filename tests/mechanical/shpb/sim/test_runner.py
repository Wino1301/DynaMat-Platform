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


# ----------------------------------------------------------------------
# *MAT strip
# ----------------------------------------------------------------------

_MESH_WITH_MAT = """\
*KEYWORD
*PART
$#  title
part one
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
