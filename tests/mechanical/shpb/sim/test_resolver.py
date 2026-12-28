"""Tests for the SHPB-sim input resolver + readiness verdict.

The pure helpers (QV extraction, CSV-column check, bundle selection,
reference-strain-rate parse) are tested hermetically with synthetic
graphs / directories. The full-resolve readiness wiring is tested against
a tmp specimen tree with the material-card resolution monkeypatched, so
no real calibration disk is needed. Two real-data tests exercise
``resolve_material_card_spec`` against the shipped active cards via the
session ``ontology_manager`` fixture and skip when those cards are absent.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.mechanical.shpb.sim import resolver as R
from dynamat.mechanical.shpb.sim.material_cards import (
    MODEL_SIMPLIFIED_JC,
    MODEL_ZA_BCC,
    MODEL_ZA_FCC,
    MaterialCardSpec,
)
from dynamat.ontology.payload_checksum import digest_file, write_checksum

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")


# ----------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------
# Note: the shared ``qv_numeric`` / ``parse_ttl`` helpers moved to
# ``sim/_rdf.py`` and are covered by ``test__rdf.py``.


class TestMissingIcColumns:

    def _csv(self, path, cols):
        import pandas as pd
        pd.DataFrame({c: [0.0, 1.0] for c in cols}).to_csv(path, index=False)
        return path

    def test_both_present(self, tmp_path):
        p = self._csv(
            tmp_path / "t.csv",
            ["time_windowed", "deformation_velocity", "other"],
        )
        assert R._missing_ic_columns(p) == []

    def test_one_missing(self, tmp_path):
        p = self._csv(tmp_path / "t.csv", ["time_windowed"])
        assert R._missing_ic_columns(p) == ["deformation_velocity"]

    def test_unreadable_returns_both(self, tmp_path):
        p = tmp_path / "nope.csv"
        assert set(R._missing_ic_columns(p)) == {
            "time_windowed", "deformation_velocity",
        }


class TestSelectModelBundle:

    def _bundle(self, root, name):
        d = root / name
        d.mkdir()
        return d

    def test_picks_highest_numbered(self, tmp_path):
        self._bundle(tmp_path, "DYNML-A356-0001_ModelGen_001")
        b3 = self._bundle(tmp_path, "DYNML-A356-0001_ModelGen_003")
        self._bundle(tmp_path, "DYNML-A356-0001_ModelGen_002")
        assert R._select_model_bundle(tmp_path, None) == b3

    def test_named_bundle(self, tmp_path):
        b1 = self._bundle(tmp_path, "DYNML-A356-0001_ModelGen_001")
        self._bundle(tmp_path, "DYNML-A356-0001_ModelGen_002")
        got = R._select_model_bundle(tmp_path, "DYNML-A356-0001_ModelGen_001")
        assert got == b1

    def test_named_missing_returns_none(self, tmp_path):
        self._bundle(tmp_path, "DYNML-A356-0001_ModelGen_001")
        assert R._select_model_bundle(tmp_path, "DYNML-A356-0001_ModelGen_009") is None

    def test_no_bundles_returns_none(self, tmp_path):
        assert R._select_model_bundle(tmp_path, None) is None


class TestReferenceStrainRateIsNotDefaulted:
    """The reference rate rides on the run summary and is never substituted.

    Regression cover for the ``dyn:ZAEnsembleParameterCard`` defect: the
    resolver used to re-parse the card TTL through its own hardcoded
    card-class list, so a card class the list had never heard of resolved
    to ``None`` and silently shipped a deck at ``epso = 1.0``. The rate now
    comes off :class:`CalibrationRunSummary` (read card-class-agnostically
    by ``CalibrationBrowseQueries``), and its absence is blocking.
    """

    def _run(self, rate):
        class _Run:
            run_dir = Path("/nonexistent")
            run_name = "ZAPINN_SS316_Ensemble_001"
            jc_params = {"C1": 590.0, "C2": 2100.0, "C3": 1e-3,
                         "C4": 5e-4, "C5": 0.0, "m": 0.77}
            model_key = MODEL_ZA_FCC
            is_active = True
            card_uri = "dyn:ZAPINN_SS316_Ensemble_001_CalibCard"
            reference_strain_rate = rate
        return _Run()

    def _patch(self, monkeypatch, run):
        class _Q:
            def __init__(self, om):
                pass

            def list_runs_for_material(self, material_uri):
                return [run]

        import dynamat.ontology.query.calibration_browse_queries as M
        monkeypatch.setattr(M, "CalibrationBrowseQueries", _Q)

    def test_rate_from_summary_reaches_the_spec(
        self, monkeypatch, ontology_manager, require_user_materials,
    ):
        # The run is patched in, but the spec still needs dyn:SS316's density
        # and modulus from the user-data material individual.
        self._patch(monkeypatch, self._run(1700.0))
        spec = R.resolve_material_card_spec(ontology_manager, "dyn:SS316")
        assert spec is not None
        assert spec.reference_strain_rate == pytest.approx(1700.0)

    @pytest.mark.parametrize("rate", [None, 0.0])
    def test_missing_rate_is_blocking_not_defaulted(
        self, monkeypatch, ontology_manager, rate,
    ):
        self._patch(monkeypatch, self._run(rate))
        issues: list[str] = []
        spec = R.resolve_material_card_spec(
            ontology_manager, "dyn:SS316", issues=issues,
        )
        assert spec is None
        assert any("reference strain rate" in i for i in issues)

    def test_second_card_reader_is_gone(self):
        """No re-parse of the card TTL: one reader, no class list to go stale."""
        assert not hasattr(R, "_reference_strain_rate")


# ----------------------------------------------------------------------
# Full-resolve readiness wiring (material-card resolution stubbed)
# ----------------------------------------------------------------------

_DUMMY_SPEC = MaterialCardSpec(
    mid=1, name="dummy", density_kg_m3=2700.0, youngs_modulus_mpa=68900.0,
    poisson_ratio=0.3, params={"A": 250.0, "B": 380.0, "n": 0.15, "C": 0.02},
)


def _make_specimen_tree(
    root: Path, specimen_id: str, *,
    material="dyn:A356", with_sets=True, with_bundle=True,
    with_processed=True, with_npz=False,
) -> Path:
    """Build a minimal on-disk specimen folder for readiness tests."""
    import pandas as pd

    sdir = root / specimen_id
    sdir.mkdir(parents=True)
    (sdir / f"{specimen_id}_specimen.ttl").write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        f"dyn:{specimen_id.replace('-', '_')} dyn:hasMaterial {material} .\n",
        encoding="utf-8",
    )
    if with_bundle:
        bundle = sdir / f"{specimen_id}_ModelGen_001"
        bundle.mkdir()
        kf = bundle / f"{specimen_id}_Model_001.k"
        body = "*KEYWORD\n*MAT_ELASTIC\n"
        if with_sets:
            body += "*SET_SEGMENT\n*SET_NODE_LIST\n"
        kf.write_text(body + "*END\n", encoding="utf-8")
        if with_npz:
            (bundle / f"{specimen_id}_Model_001.npz").write_bytes(b"\x00")
    if with_processed:
        proc = sdir / "processed"
        proc.mkdir()
        pd.DataFrame(
            {"time_windowed": [0.0, 1.0], "deformation_velocity": [0.0, 10.0]}
        ).to_csv(proc / f"{specimen_id}_SHPBTest_processed.csv", index=False)
    return sdir


@pytest.fixture
def patched_resolver(monkeypatch, tmp_path):
    """Point ``resolve_specimen_dir`` at tmp + stub the material card."""
    from dynamat import config as config_mod

    root = tmp_path / "specimens"
    root.mkdir()

    def fake_resolve(specimen_id):
        return root / specimen_id

    monkeypatch.setattr(config_mod.config, "resolve_specimen_dir", fake_resolve)
    monkeypatch.setattr(
        R, "resolve_material_card_spec",
        lambda om, uri, **kw: _DUMMY_SPEC,
    )
    return root


class TestSourceFile:
    """The processed file a run reads its velocity from, and the analysis that made it."""

    TEST = DYN.DYNML_A356_0001_SHPBTest
    ANALYSIS = DYN.DYNML_A356_0001_SHPBTest_Analysis_20261219T101500

    @pytest.fixture
    def resolved(self, tmp_path):
        from types import SimpleNamespace

        folder = _make_specimen_tree(tmp_path, "DYNML-A356-0001")
        made = folder / "processed" / "DYNML-A356-0001_SHPBTest_processed.csv"
        path = made.rename(made.with_name("DYNML_A356_0001_SHPBTest_processed.csv"))
        return SimpleNamespace(processed_csv=path, source_test_uri=str(self.TEST))

    def _record(self, path, *files):
        record = Graph()
        record.add((self.TEST, DYN.hasAnalysis, self.ANALYSIS))
        for file in files:
            node = DYN[file.name.replace(".", "_")]
            record.add((node, DYN.hasFileName, Literal(file.name)))
            write_checksum(record, node, digest_file(file))
        record.serialize(path.parents[1] / "DYNML_A356_0001_SHPBTest.ttl", format="turtle")

    def test_recorded_file(self, resolved):
        path = resolved.processed_csv
        self._record(path, path)
        digest = digest_file(path)
        name = f"DYNML_A356_0001_SHPBTest_processed_csv_{digest[:8]}"
        assert R.source_file(resolved) == ({str(DYN[name]): digest}, str(self.ANALYSIS))

    def test_changed_or_undescribed_file_names_no_analysis(self, resolved):
        import pandas as pd

        path = resolved.processed_csv
        assert R.source_file(resolved)[1] is None  # no record
        self._record(path, path)
        pd.DataFrame({"time_windowed": [0.0], "deformation_velocity": [9.0]}).to_csv(path, index=False)
        files, analysis = R.source_file(resolved)
        assert list(files.values()) == [digest_file(path)] and analysis is None

    def test_without_a_file_or_a_test(self, resolved):
        resolved.source_test_uri = None
        assert R.source_file(resolved) == ({}, None)


class TestResolveSpecimenSimInputs:

    def test_ready_when_complete(self, patched_resolver, ontology_manager):
        _make_specimen_tree(patched_resolver, "DYNML-A356-0001")
        out = R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-A356-0001")
        assert out.is_ready, out.issues
        assert out.material_uri.endswith("#A356")
        assert out.mesh_has_boundary_sets is True
        assert out.mesh_source == "specimen"
        assert out.material_spec is _DUMMY_SPEC
        assert out.processed_csv is not None

    def test_missing_specimen_folder(self, patched_resolver, ontology_manager):
        out = R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-NOPE-9999")
        assert not out.is_ready
        assert any("folder not found" in i for i in out.issues)

    def test_mesh_without_sets_blocks(self, patched_resolver, ontology_manager):
        _make_specimen_tree(
            patched_resolver, "DYNML-A356-0002", with_sets=False, with_npz=True,
        )
        out = R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-A356-0002")
        assert not out.is_ready
        assert out.mesh_has_boundary_sets is False
        assert any("boundary sets" in i for i in out.issues)
        # npz present -> the issue advertises re-exportability.
        assert any("re-exportable" in i for i in out.issues)

    def test_missing_bundle_blocks(self, patched_resolver, ontology_manager):
        _make_specimen_tree(
            patched_resolver, "DYNML-A356-0003", with_bundle=False,
        )
        out = R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-A356-0003")
        assert any("mesh bundle" in i for i in out.issues)

    def test_missing_processed_csv_blocks(self, patched_resolver, ontology_manager):
        _make_specimen_tree(
            patched_resolver, "DYNML-A356-0004", with_processed=False,
        )
        out = R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-A356-0004")
        assert any("No processed SHPB CSV" in i for i in out.issues)

    def test_no_material_triple_blocks(
        self, patched_resolver, ontology_manager,
    ):
        sdir = patched_resolver / "DYNML-A356-0005"
        sdir.mkdir(parents=True)
        (sdir / "DYNML-A356-0005_specimen.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:DYNML_A356_0005 dyn:hasOriginalLength 10.0 .\n",
            encoding="utf-8",
        )
        out = R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-A356-0005")
        assert any("hasMaterial" in i for i in out.issues)


class TestCardRanges:
    """The deck's loading signal against the card's ranges (2026-12-27).

    The deck imposes a deformation velocity; its card was trained on strain
    rate, so the resolver works the rate out and warns (it does not block)
    when the signal leaves the card's ranges.  The deck's ``$`` header
    names the card, the ranges and the warning.
    """

    @pytest.fixture
    def tree(self, monkeypatch, tmp_path, ontology_manager):
        import numpy as np
        import pandas as pd

        from dynamat import config as config_mod
        from dynamat.models.calibration.io.applicability import ApplicabilityRanges

        ranges = ApplicabilityRanges(strain=(0.002, 0.41), strain_rate=(218.3, 4743.0))
        root = tmp_path / "specimens"
        root.mkdir()
        monkeypatch.setattr(config_mod.config, "resolve_specimen_dir", lambda sid: root / sid)

        def card(om, uri, *, provenance=None, **kwargs):
            if provenance is not None:
                provenance.update(card_uri="dyn:JCPINN_A356_001_CalibCard",
                                  run_name="JCPINN_A356_001", applicability=ranges)
            return _DUMMY_SPEC

        monkeypatch.setattr(R, "resolve_material_card_spec", card)

        def specimen(velocity):
            sdir = _make_specimen_tree(root, "DYNML-A356-0001")
            (sdir / "DYNML-A356-0001_specimen.ttl").write_text(
                "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
                "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
                "dyn:DYNML_A356_0001 dyn:hasMaterial dyn:A356 ;\n"
                "    dyn:hasOriginalHeight [ a qudt:QuantityValue ; qudt:numericValue 6.5 ] .\n",
                encoding="utf-8")
            time_ms = np.linspace(-0.01, 0.2, 421)
            shape = np.clip(np.minimum(time_ms / 0.02, (0.17 - time_ms) / 0.02), 0.0, 1.0)
            pd.DataFrame({
                "time_windowed": time_ms, "deformation_velocity": velocity * shape,
                "true_stress_1w": 300.0 * shape,
            }).to_csv(next((sdir / "processed").glob("*.csv")), index=False)
            return R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-A356-0001")

        return ranges, specimen

    def test_a_signal_inside_the_card_is_quiet(self, tree):
        ranges, specimen = tree
        out = specimen(10.0)
        assert out.is_ready and out.card_ranges is ranges
        assert out.range_warnings == ()

    def test_a_fast_signal_warns_and_stays_ready(self, tree):
        _ranges, specimen = tree
        out = specimen(40.0)
        assert out.is_ready, out.issues
        assert [w.split(" reaches")[0] for w in out.range_warnings] == [
            "The strain", "The strain rate"]
        assert set(out.range_warnings) <= set(out.warnings)

    def test_the_deck_header_names_the_card_and_the_warning(self, tree, tmp_path, caplog):
        pytest.importorskip("ansys.dyna.core")
        from dynamat.mechanical.shpb.sim.runner import prepare_deck

        _ranges, specimen = tree
        out = specimen(40.0)
        _mesh, deck = prepare_deck(out, tmp_path / "run")
        head = deck.read_text(encoding="utf-8").split("*KEYWORD")[0].splitlines()
        assert head[0] == "$ Material card: JCPINN_A356_001"
        assert head[1] == "$   dyn:JCPINN_A356_001_CalibCard"
        assert "$ Outside the card's ranges:" in head
        assert all(line.startswith("$") and len(line) <= 80 for line in head)
        assert "The strain rate reaches" in caplog.text


class TestExplicitMeshBundle:
    """An explicit mesh_bundle bypasses auto-select; source derives from path."""

    def test_explicit_specimen_bundle(self, patched_resolver, ontology_manager):
        _make_specimen_tree(patched_resolver, "DYNML-A356-0001")
        bundle = (
            patched_resolver / "DYNML-A356-0001" / "DYNML-A356-0001_ModelGen_001"
        )
        out = R.resolve_specimen_sim_inputs(
            ontology_manager, "DYNML-A356-0001", mesh_bundle=bundle,
        )
        assert out.is_ready, out.issues
        assert out.mesh_source == "specimen"
        assert out.mesh_kfile == bundle / "DYNML-A356-0001_Model_001.k"

    def test_explicit_batch_bundle(
        self, patched_resolver, ontology_manager, tmp_path,
    ):
        _make_specimen_tree(patched_resolver, "DYNML-A356-0001", with_bundle=False)
        # A bundle OUTSIDE the specimen folder is classified as "batch".
        batch_bundle = tmp_path / "batches" / "BATCH_X" / "BATCH_X_ModelGen_002"
        batch_bundle.mkdir(parents=True)
        (batch_bundle / "BATCH_X_Model_002.k").write_text(
            "*KEYWORD\n*MAT_ELASTIC\n*SET_SEGMENT\n*END\n", encoding="utf-8",
        )
        out = R.resolve_specimen_sim_inputs(
            ontology_manager, "DYNML-A356-0001", mesh_bundle=batch_bundle,
        )
        assert out.mesh_source == "batch"
        assert out.mesh_has_boundary_sets is True

    def test_explicit_missing_bundle_blocks(
        self, patched_resolver, ontology_manager, tmp_path,
    ):
        _make_specimen_tree(patched_resolver, "DYNML-A356-0001", with_bundle=False)
        out = R.resolve_specimen_sim_inputs(
            ontology_manager, "DYNML-A356-0001", mesh_bundle=tmp_path / "nope",
        )
        assert not out.is_ready
        assert any("Mesh bundle not found" in i for i in out.issues)


# ----------------------------------------------------------------------
# Real-data material-card resolution
# ----------------------------------------------------------------------

class TestBatchMeshFallback:
    """A specimen with no per-specimen mesh resolves its batch's shared mesh."""

    def _setup(self, monkeypatch, tmp_path, *, with_specimen_model):
        from dynamat import config as config_mod
        spec_root = tmp_path / "specimens"
        spec_root.mkdir()
        batch_root = tmp_path / "batches"
        batch_root.mkdir()
        monkeypatch.setattr(
            config_mod.config, "resolve_specimen_dir", lambda sid: spec_root / sid,
        )
        monkeypatch.setattr(
            config_mod.config, "resolve_batch_dir", lambda bid: batch_root / bid,
        )
        monkeypatch.setattr(
            R, "resolve_material_card_spec", lambda om, uri, **kw: _DUMMY_SPEC,
        )

        sdir = spec_root / "DYNML-A356-0010"
        sdir.mkdir()
        (sdir / "DYNML-A356-0010_specimen.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:DYNML_A356_0010 dyn:hasMaterial dyn:A356 ;\n"
            "    dyn:hasSpecimenBatchID dyn:BATCH_X .\n",
            encoding="utf-8",
        )
        import pandas as pd
        proc = sdir / "processed"
        proc.mkdir()
        pd.DataFrame(
            {"time_windowed": [0.0, 1.0], "deformation_velocity": [0.0, 10.0]}
        ).to_csv(proc / "DYNML-A356-0010_SHPBTest_processed.csv", index=False)

        # Batch-level mesh bundle.
        bbundle = batch_root / "BATCH_X" / "BATCH_X_ModelGen_001"
        bbundle.mkdir(parents=True)
        (bbundle / "BATCH_X_Model_001.k").write_text(
            "*KEYWORD\n*SET_SEGMENT\n*END\n", encoding="utf-8",
        )

        if with_specimen_model:
            sbundle = sdir / "DYNML-A356-0010_ModelGen_001"
            sbundle.mkdir()
            (sbundle / "DYNML-A356-0010_Model_001.k").write_text(
                "*KEYWORD\n*SET_SEGMENT\n*END\n", encoding="utf-8",
            )
        return spec_root, batch_root

    def test_falls_back_to_batch_mesh(self, monkeypatch, tmp_path, ontology_manager):
        self._setup(monkeypatch, tmp_path, with_specimen_model=False)
        out = R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-A356-0010")
        assert out.mesh_source == "batch"
        assert out.mesh_kfile is not None
        assert out.mesh_kfile.name == "BATCH_X_Model_001.k"
        assert out.mesh_has_boundary_sets is True
        assert out.is_ready, out.issues

    def test_specimen_model_overrides_batch(self, monkeypatch, tmp_path, ontology_manager):
        self._setup(monkeypatch, tmp_path, with_specimen_model=True)
        out = R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-A356-0010")
        assert out.mesh_source == "specimen"
        assert out.mesh_kfile.name == "DYNML-A356-0010_Model_001.k"

    def test_a_batch_mesh_names_its_model_and_file(self, monkeypatch, tmp_path, ontology_manager):
        """A batch's mesh is a manufacturing instance; until 2026-12-22 it was not found."""
        _, batch_root = self._setup(monkeypatch, tmp_path, with_specimen_model=False)
        bundle = batch_root / "BATCH_X" / "BATCH_X_ModelGen_001"
        (bundle / "BATCH_X_ModelGen_001.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            "dyn:BATCH_X_Model_001 a dyn:MonolithicManufacturingInstance .\n"
            "dyn:BATCH_X_Model_001_KFile a dyn:ModelGenArtifact ;\n"
            '    dyn:hasFileName "BATCH_X_Model_001.k"^^xsd:string .\n'
            "dyn:BATCH_X_Model_001_NPZ a dyn:ModelGenArtifact ;\n"
            '    dyn:hasFileName "BATCH_X_Model_001.npz"^^xsd:string .\n',
            encoding="utf-8",
        )
        out = R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-A356-0010")
        assert out.mesh_model_uri == str(DYN.BATCH_X_Model_001)
        assert out.mesh_file_uri == str(DYN.BATCH_X_Model_001_KFile)
        assert R.mesh_file(out) == {str(DYN.BATCH_X_Model_001_KFile): digest_file(out.mesh_kfile)}

    def test_a_mesh_its_record_does_not_describe(self, monkeypatch, tmp_path, ontology_manager):
        self._setup(monkeypatch, tmp_path, with_specimen_model=False)
        out = R.resolve_specimen_sim_inputs(ontology_manager, "DYNML-A356-0010")
        assert out.mesh_model_uri is None and out.mesh_file_uri is None
        assert R.mesh_file(out) == {}


class TestMeshCandidates:
    """Mesh-variant enumeration for the panel + the runner's per-specimen plan."""

    def _setup(self, monkeypatch, tmp_path):
        from dynamat import config as config_mod

        spec_root = tmp_path / "specimens"
        spec_root.mkdir()
        batch_root = tmp_path / "batches"
        batch_root.mkdir()
        monkeypatch.setattr(
            config_mod.config, "resolve_specimen_dir", lambda sid: spec_root / sid,
        )
        monkeypatch.setattr(
            config_mod.config, "resolve_batch_dir", lambda bid: batch_root / bid,
        )

        sdir = spec_root / "DYNML-A356-0010"
        sdir.mkdir()
        (sdir / "DYNML-A356-0010_specimen.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:DYNML_A356_0010 dyn:hasMaterial dyn:A356 ;\n"
            "    dyn:hasSpecimenBatchID dyn:BATCH_X .\n",
            encoding="utf-8",
        )

        # Two batch variants: 001 sets-ready (+ a ModelGen ttl), 002 not.
        b1 = batch_root / "BATCH_X" / "BATCH_X_ModelGen_001"
        b1.mkdir(parents=True)
        (b1 / "BATCH_X_Model_001.k").write_text(
            "*KEYWORD\n*SET_SEGMENT\n*END\n", encoding="utf-8",
        )
        (b1 / "BATCH_X_ModelGen_001.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:BATCH_X_Model_001 a dyn:ModelInstance .\n",
            encoding="utf-8",
        )
        b2 = batch_root / "BATCH_X" / "BATCH_X_ModelGen_002"
        b2.mkdir(parents=True)
        (b2 / "BATCH_X_Model_002.k").write_text(
            "*KEYWORD\n*END\n", encoding="utf-8",  # no sets
        )

        # One specimen override.
        s1 = sdir / "DYNML-A356-0010_ModelGen_001"
        s1.mkdir()
        (s1 / "DYNML-A356-0010_Model_001.k").write_text(
            "*KEYWORD\n*SET_SEGMENT\n*END\n", encoding="utf-8",
        )
        return spec_root, batch_root

    def test_batch_candidates_sorted_with_sets_flag(
        self, monkeypatch, tmp_path, ontology_manager,
    ):
        self._setup(monkeypatch, tmp_path)
        cands = R.list_batch_mesh_candidates(ontology_manager, "dyn:BATCH_X")
        assert [c.label for c in cands] == ["BATCH_X_Model_001", "BATCH_X_Model_002"]
        assert all(c.source == "batch" for c in cands)
        assert [c.has_sets for c in cands] == [True, False]
        assert cands[0].model_uri.endswith("#BATCH_X_Model_001")

    def test_specimen_candidates_batch_first_then_override(
        self, monkeypatch, tmp_path, ontology_manager,
    ):
        self._setup(monkeypatch, tmp_path)
        cands = R.list_specimen_mesh_candidates(ontology_manager, "DYNML-A356-0010")
        assert [c.source for c in cands] == ["batch", "batch", "specimen"]
        assert cands[-1].label == "DYNML-A356-0010_Model_001"

    def test_batch_candidates_empty_when_no_folder(
        self, monkeypatch, tmp_path, ontology_manager,
    ):
        self._setup(monkeypatch, tmp_path)
        assert R.list_batch_mesh_candidates(ontology_manager, "dyn:BATCH_NOPE") == []


#: Parameters each constitutive model's card must resolve, by model key.
_REQUIRED_PARAMS: dict[str, set[str]] = {
    MODEL_SIMPLIFIED_JC: {"A", "B", "n", "C"},
    MODEL_ZA_FCC: {"C1", "C2", "C3", "C4", "C5", "m"},
    MODEL_ZA_BCC: {"C1", "C2", "C3", "C4", "C5", "C6", "n"},
}


class TestResolveMaterialCardSpecRealData:

    @pytest.mark.parametrize(
        "material_uri, expect_ref_rate",
        [("dyn:A356", True), ("dyn:SS316", True)],
    )
    def test_active_card_builds_spec(
        self, ontology_manager, material_uri, expect_ref_rate,
    ):
        """The resolver reads whichever card is flagged active on disk.

        That may be Johnson-Cook or Zerilli-Armstrong, so the parameter
        contract is asserted per resolved model rather than against a fixed
        key set -- pinning JC keys here made the test a hostage of which
        calibration happened to be active (it broke when SS316's active
        card became ZA).
        """
        warnings: list[str] = []
        spec = R.resolve_material_card_spec(
            ontology_manager, material_uri, warnings=warnings,
        )
        if spec is None:
            pytest.skip(f"No active calibration card on disk for {material_uri}")
        required = _REQUIRED_PARAMS[spec.model]
        assert required <= set(spec.params)
        # The leading flow-stress term is positive in every model.
        assert spec.params["A" if spec.model == MODEL_SIMPLIFIED_JC else "C1"] > 0
        assert spec.density_kg_m3 > 1000.0      # kg/m^3, not g/cm^3
        assert spec.youngs_modulus_mpa > 1000.0  # MPa
        assert 0.0 < spec.poisson_ratio < 0.5
        if expect_ref_rate:
            assert spec.reference_strain_rate > 1.0

    def test_unknown_material_returns_none(self, ontology_manager):
        spec = R.resolve_material_card_spec(ontology_manager, "dyn:NoSuchMaterial999")
        assert spec is None

    def test_provenance_carries_card_uri_and_run_name(self, ontology_manager):
        """Both provenance keys land — the URI for ``prov:used``, the run
        name for the batch runner's Card column."""
        prov: dict = {}
        spec = R.resolve_material_card_spec(
            ontology_manager, "dyn:SS316", provenance=prov, warnings=[],
        )
        if spec is None:
            pytest.skip("No active calibration card on disk for dyn:SS316")
        assert prov.get("card_uri")
        assert prov.get("run_name")

    def test_poisson_comes_from_the_material_not_the_fallback(
        self, ontology_manager,
    ):
        """The deck must carry the material's own ratio.

        Regression: the resolver read ``dyn:hasPoissonRatio`` while every
        material individual is authored with ``dyn:hasPoissonsRatio`` (the
        GUI-annotated, SHACL-shaped spelling). The lookup never hit, so
        every deck silently shipped the ``_DEFAULT_POISSON`` fallback —
        with only a warning to show for it. Asserted against the graph
        rather than a literal so it survives a material-property edit.
        """
        from dynamat.mechanical.shpb.sim._rdf import qv_numeric

        mat = URIRef(str(
            ontology_manager.namespace_manager.resolve_prefixed_uri("dyn:SS316")
        ))
        authored = qv_numeric(ontology_manager.graph, mat, DYN.hasPoissonsRatio)
        if authored is None:
            pytest.skip("dyn:SS316 carries no Poisson's ratio")

        warnings: list[str] = []
        spec = R.resolve_material_card_spec(
            ontology_manager, "dyn:SS316", warnings=warnings,
        )
        if spec is None:
            pytest.skip("No active calibration card on disk for dyn:SS316")

        assert spec.poisson_ratio == pytest.approx(authored)
        assert not [w for w in warnings if "Poisson" in w]

    def test_material_without_a_ratio_falls_back_with_a_warning(
        self, ontology_manager, monkeypatch,
    ):
        """The fallback path still works — it just must not be the norm."""
        from dynamat.mechanical.shpb.sim._rdf import qv_numeric as real_qv

        monkeypatch.setattr(
            R, "qv_numeric",
            lambda g, s, p: None if p == DYN.hasPoissonsRatio
            else real_qv(g, s, p),
        )
        warnings: list[str] = []
        spec = R.resolve_material_card_spec(
            ontology_manager, "dyn:SS316", warnings=warnings,
        )
        if spec is None:
            pytest.skip("No active calibration card on disk for dyn:SS316")
        assert spec.poisson_ratio == R._DEFAULT_POISSON
        assert [w for w in warnings if "Poisson" in w]


class TestDeckBinding:
    """The one place that answers "is this card deck-ready?".

    Both :func:`resolve_material_card_spec` and the Model Browser's
    promote guard read it; if they ever disagree the browser shows an
    active card the runner refuses to build a deck from.
    """

    def test_johnson_cook_binds_to_simplified_card_without_m(self):
        binding = R.deck_binding("johnson_cook")
        assert binding.model == R.MODEL_SIMPLIFIED_JC
        assert binding.param_keys == ("A", "B", "n", "C")
        # *MAT_SIMPLIFIED_JOHNSON_COOK has no thermal-softening term, so a
        # card without m is still deck-ready.
        assert "m" not in binding.param_keys

    @pytest.mark.parametrize(
        "model_key", ["zerilli_armstrong_fcc", "zerilli_armstrong_bcc"],
    )
    def test_zerilli_armstrong_binds_to_its_own_full_param_set(self, model_key):
        from dynamat.models.constitutive import get_model

        binding = R.deck_binding(model_key)
        assert binding.model == model_key
        assert binding.param_keys == tuple(get_model(model_key).param_names)

    def test_unknown_model_raises(self):
        with pytest.raises(KeyError):
            R.deck_binding("not_a_model")
