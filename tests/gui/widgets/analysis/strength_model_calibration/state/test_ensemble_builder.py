"""Tests for the post-hoc ensemble state builder.

End-to-end over *real* miniature runs: two seeds trained with
:class:`PINNTrainer` (the same fixture recipe the ensemble snapshot
suite uses), dressed as exported single-seed run folders (activity +
card TTLs, training-card JSON), then assembled by
:func:`build_posthoc_ensemble_state` with the experiment loader
stubbed to return the miniature dataset.

The load-bearing assertions:

- the built state walks and quacks like a loaded ensemble
  (``is_ensemble()`` via ``consensus_params``, seed results patched
  with snapshot heads, consensus == median of those heads);
- the member folders are **never written to** — re-derivation lands
  in the staging tree only;
- member identities (card / activity URIs) ride on
  ``state.ensemble_members`` for the export writer.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdflib import BNode, Graph, Literal, OWL, RDF, RDFS, URIRef
from rdflib.namespace import XSD

pytest.importorskip("torch")

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (  # noqa: E402
    DYN_NS,
    METHOD_PINN,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state._ensemble_builder import (  # noqa: E402
    build_posthoc_ensemble_state,
)
from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402
from dynamat.models.calibration.pinn.ensemble._aggregation import (  # noqa: E402
    aggregate_params,
)

# Reuse the snapshot suite's miniature dataset / trainer config — the
# same relative-import idiom tests/models/calibration/pinn/ensemble/
# uses (importlib import mode gives test modules package context).
from ......models.calibration.pinn.assessment.test_snapshot import (  # noqa: E402
    _make_config,
    _make_dataset,
)

QUDT = "http://qudt.org/schema/qudt/"
MATERIAL_URI = "dyn:TestMaterial"


def _snapshot_tree(root: Path) -> set[str]:
    """Relative paths of every file under ``root``, for no-write checks."""
    return {
        str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
    }


def _dress_as_exported_run(run_dir: Path, run_name: str, seed: int) -> None:
    """Write the TTL + JSON artefacts the builder's readers expect."""
    g = Graph()
    activity = URIRef(f"{DYN_NS}{run_name}_CalibActivity")
    g.add((activity, RDF.type, URIRef(f"{DYN_NS}JCCalibrationActivity")))
    g.add((activity, RDF.type, OWL.NamedIndividual))
    g.add((activity, URIRef(f"{DYN_NS}hasMethod"), URIRef(f"{DYN_NS}PINN")))
    g.add((activity, URIRef(f"{DYN_NS}usedJCBounds"),
           URIRef(f"{DYN_NS}JC_Bounds_TM_001")))
    cfg = BNode()
    g.add((activity, URIRef(f"{DYN_NS}hasCalibrationConfig"), cfg))
    g.add((cfg, URIRef(f"{DYN_NS}hasStressDropFraction"),
           Literal(0.85, datatype=XSD.double)))
    hp = BNode()
    g.add((activity, URIRef(f"{DYN_NS}hasHyperparameterConfig"), hp))
    # Architecture matching the miniature trainer config so the
    # reconstructed TrainingConfig agrees with the checkpoints.
    g.add((hp, URIRef(f"{DYN_NS}hasBranchDims"),
           Literal("4,4", datatype=XSD.string)))
    g.add((hp, URIRef(f"{DYN_NS}hasCouplingDims"),
           Literal("none", datatype=XSD.string)))
    g.add((hp, URIRef(f"{DYN_NS}hasActivation"),
           Literal("tanh", datatype=XSD.string)))
    g.add((hp, URIRef(f"{DYN_NS}hasSeed"),
           Literal(seed, datatype=XSD.integer)))
    g.serialize(
        destination=str(run_dir / f"{run_name}_calibration_activity.ttl"),
        format="turtle",
    )

    g = Graph()
    card = URIRef(f"{DYN_NS}{run_name}_CalibCard")
    g.add((card, RDF.type, URIRef(f"{DYN_NS}JCParameterCard")))
    g.add((card, URIRef(f"{DYN_NS}forMaterial"),
           URIRef(f"{DYN_NS}TestMaterial")))
    qv = BNode()
    g.add((card, URIRef(f"{DYN_NS}hasJCYieldStrength"), qv))
    g.add((qv, URIRef(f"{QUDT}numericValue"),
           Literal(300.0, datatype=XSD.double)))
    g.serialize(
        destination=str(run_dir / f"{run_name}_parameter_card.ttl"),
        format="turtle",
    )

    (run_dir / f"{run_name}_training_card.json").write_text(json.dumps({
        "seed": seed,
        "export_snapshot": "final",
        "tests": [{"test_id": "T1"}, {"test_id": "T2"}],
    }))


@pytest.fixture(scope="module")
def member_runs(tmp_path_factory):
    """Two trained miniature runs dressed as exported member folders."""
    material_root = tmp_path_factory.mktemp("TestMaterial")
    dataset = _make_dataset()
    member_dirs = []
    for index, seed in enumerate((11, 22), start=1):
        run_name = f"JCPINN_TM_{index:03d}"
        run_dir = material_root / "single_seed" / run_name
        run_dir.mkdir(parents=True)
        PINNTrainer(
            dataset, _make_config(), output_dir=run_dir, seed=seed,
        ).train()
        _dress_as_exported_run(run_dir, run_name, seed)
        member_dirs.append(run_dir)
    return member_dirs, dataset


@pytest.fixture
def fake_om(member_runs, monkeypatch):
    """OntologyManager double + experiment-loader stub."""
    _member_dirs, dataset = member_runs
    g = Graph()
    g.add((URIRef(f"{DYN_NS}TestMaterial"), RDFS.label,
           Literal("TestMaterial", lang="en")))
    om = SimpleNamespace(graph=g)

    class FakeLoader:
        def __init__(self, _om):
            pass

        def load(self, material_uri, **kwargs):
            return dataset

    monkeypatch.setattr(
        "dynamat.ontology.query.calibration_experiment_loader."
        "CalibrationExperimentLoader",
        FakeLoader,
    )
    return om


class TestBuildPosthocEnsembleState:

    @pytest.fixture(autouse=True)
    def _built(self, member_runs, fake_om, tmp_path):
        member_dirs, _dataset = member_runs
        self.member_dirs = member_dirs
        self.before = [_snapshot_tree(d) for d in member_dirs]
        self.state = build_posthoc_ensemble_state(
            member_dirs, fake_om,
            staging_root=tmp_path / "staging",
        )

    def test_state_is_ensemble_shaped(self):
        assert self.state.is_posthoc_ensemble()
        assert self.state.is_ensemble()
        assert self.state.ensemble_enabled
        assert self.state.ensemble_size == 2
        result = self.state.training_result
        assert len(result.seed_results) == 2
        assert result.consensus_params  # non-empty median head

    def test_consensus_is_median_of_snapshot_heads(self):
        result = self.state.training_result
        heads = [
            dict(sr.training_result.jc_params)
            for sr in result.seed_results
        ]
        expected, _iqr, _idx = aggregate_params(heads)
        assert result.consensus_params == pytest.approx(expected)

    def test_consensus_assessment_populated_at_build(self):
        # The gap a *loaded* ensemble has (empty until a snapshot
        # rebuild) must not exist on a *built* one.
        assert self.state.training_result.consensus_assessment

    def test_member_folders_untouched(self):
        after = [_snapshot_tree(d) for d in self.member_dirs]
        assert after == self.before

    def test_seed_outputs_point_at_staging_not_members(self):
        for sr in self.state.training_result.seed_results:
            for member_dir in self.member_dirs:
                assert not Path(sr.output_dir).is_relative_to(member_dir)
            assert (Path(sr.output_dir) / "assessment").is_dir()

    def test_member_identities_recorded_for_export(self):
        members = self.state.ensemble_members
        assert [m["run_name"] for m in members] == [
            "JCPINN_TM_001", "JCPINN_TM_002",
        ]
        assert members[0]["card_uri"] == f"{DYN_NS}JCPINN_TM_001_CalibCard"
        assert members[0]["activity_uri"] == (
            f"{DYN_NS}JCPINN_TM_001_CalibActivity"
        )

    def test_shared_config_restored_from_first_member(self):
        assert self.state.material_uri == f"{DYN_NS}TestMaterial"
        assert self.state.method_uri == METHOD_PINN
        assert self.state.selected_bounds_uri == f"{DYN_NS}JC_Bounds_TM_001"
        assert self.state.training_config.branch_dims == (4, 4)

    def test_effective_stage_recorded_for_export(self):
        # 40-epoch miniature runs never latch best_clean, so every
        # member fell back to final and the honest record is "final".
        assert self.state.calibration_config_form_data[
            f"{DYN_NS}hasExportSnapshot"
        ] == "final"
        stages = {
            sr.snapshot_stage
            for sr in self.state.training_result.seed_results
        }
        assert stages == {"final"}

    def test_posthoc_bundle_stashed(self):
        assert self.state.posthoc_bundle is not None
        assert self.state.posthoc_bundle.effective_stage() == "final"

    def test_output_dir_is_staging_root(self):
        for member_dir in self.member_dirs:
            assert self.state.output_dir != member_dir


class TestBuilderGuards:

    def test_empty_members_raise(self, fake_om):
        with pytest.raises(ValueError, match="no members"):
            build_posthoc_ensemble_state([], fake_om)


class TestEnsembleBuildWorker:
    """Signal contract only — the heavy path is covered above."""

    def test_run_emits_finished_ok(self, qapp, monkeypatch, tmp_path):
        from dynamat.gui.widgets.analysis.strength_model_calibration.workers import (
            ensemble_build_worker,
        )

        sentinel = object()
        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration."
            "state._ensemble_builder.build_posthoc_ensemble_state",
            lambda *a, **kw: sentinel,
        )
        worker = ensemble_build_worker.EnsembleBuildWorker(
            [tmp_path], ontology_manager=None,
        )
        received: list = []
        worker.finished_ok.connect(received.append)
        worker.run()  # synchronous — QThread.run in the current thread
        assert received == [sentinel]

    def test_run_emits_finished_error_on_failure(
        self, qapp, monkeypatch, tmp_path,
    ):
        from dynamat.gui.widgets.analysis.strength_model_calibration.workers import (
            ensemble_build_worker,
        )

        def boom(*_a, **_kw):
            raise RuntimeError("synthetic build failure")

        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration."
            "state._ensemble_builder.build_posthoc_ensemble_state",
            boom,
        )
        worker = ensemble_build_worker.EnsembleBuildWorker(
            [tmp_path], ontology_manager=None,
        )
        errors: list[str] = []
        worker.finished_error.connect(errors.append)
        worker.run()
        assert errors and "synthetic build failure" in errors[0]
