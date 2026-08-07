"""Tests for the Build-Ensemble eligibility engine.

Two layers, matching the module's split:

- Rule matrix over hand-built :class:`MemberProfile` objects — pure,
  no filesystem — pinning each blocker/warning code from the agreed
  rule table (same material/bounds/model/architecture/fixed-params =
  blockers; dataset/config/stage/seed/T*_ref divergence = warnings).
- Integration through :func:`evaluate_ensemble_selection` over
  minimal on-disk run folders (activity TTL + card TTL + JSON +
  checkpoint file), pinning the profiling readers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rdflib import BNode, Graph, Literal, OWL, RDF, URIRef
from rdflib.namespace import XSD

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    DYN_NS,
    METHOD_PINN,
    METHOD_SIMPLIFIED_FIT,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state._ensemble_eligibility import (
    EligibilityIssue,
    EligibilityReport,
    MemberProfile,
    _check_profiles,
    evaluate_ensemble_selection,
    profile_member_run,
)
from dynamat.models.calibration.pinn.core.config import TrainingConfig

QUDT = "http://qudt.org/schema/qudt/"


# ===========================================================================
# Profile factory (pure layer)
# ===========================================================================

def _profile(name: str = "JCPINN_A356_001", **overrides) -> MemberProfile:
    """Build a MemberProfile with sane defaults, overridable per test."""
    cfg_overrides = overrides.pop("cfg", {})
    cfg = TrainingConfig(**cfg_overrides)
    defaults = dict(
        run_dir=Path(f"/runs/{name}"),
        run_name=name,
        is_ensemble=False,
        method_uri=METHOD_PINN,
        model_key="johnson_cook",
        material_uri=f"{DYN_NS}A356",
        bounds_uri=f"{DYN_NS}JC_Bounds_A356_001",
        card_uri=f"{DYN_NS}{name}_CalibCard",
        activity_uri=f"{DYN_NS}{name}_CalibActivity",
        seed=42,
        snapshot_stage="best_clean",
        test_ids=("T1", "T2", "T3"),
        surface_tstar_ref=0.04,
        training_config=cfg,
        available_stages=("best_clean", "final"),
    )
    defaults.update(overrides)
    return MemberProfile(**defaults)


def _codes(issues: list[EligibilityIssue]) -> set[str]:
    return {i.code for i in issues}


def _trio(**common) -> list[MemberProfile]:
    """Three members identical except for seed — the canonical OK set."""
    return [
        _profile("JCPINN_A356_001", seed=42, **common),
        _profile("JCPINN_A356_002", seed=43, **common),
        _profile("JCPINN_A356_003", seed=44, **common),
    ]


# ===========================================================================
# Rule matrix — blockers
# ===========================================================================

class TestBlockers:

    def test_identical_except_seed_is_clean(self):
        issues = _check_profiles(_trio())
        assert issues == []

    def test_member_count_below_minimum(self):
        issues = _check_profiles([_profile(), _profile("JCPINN_A356_002")])
        assert "member-count" in _codes(issues)

    def test_mixed_material_blocks(self):
        members = _trio()
        members[2] = _profile(
            "JCPINN_SS316_001", material_uri=f"{DYN_NS}SS316", seed=44,
        )
        issues = _check_profiles(members)
        assert "material" in _codes(issues)

    def test_mixed_bounds_blocks(self):
        members = _trio()
        members[1] = _profile(
            "JCPINN_A356_002", seed=43,
            bounds_uri=f"{DYN_NS}JC_Bounds_A356_002",
        )
        assert "bounds" in _codes(_check_profiles(members))

    def test_missing_bounds_link_warns_not_blocks(self):
        # Absent = unknown, not different: pre-link runs and old
        # trained-ensemble per-seed artefacts record no bounds at all.
        members = _trio()
        members[1] = _profile("JCPINN_A356_002", seed=43, bounds_uri=None)
        issues = _check_profiles(members)
        assert "bounds" not in _codes(issues)
        warning = next(i for i in issues if i.code == "bounds-unknown")
        assert warning.severity == "warning"
        assert "JCPINN_A356_002" in warning.message

    def test_all_bounds_unknown_warns_once(self):
        members = _trio(bounds_uri=None)
        issues = _check_profiles(members)
        assert "bounds" not in _codes(issues)
        assert "bounds-unknown" in _codes(issues)

    def test_mixed_model_blocks(self):
        members = _trio()
        members[0] = _profile(
            "ZAPINN_A356_001", model_key="zerilli_armstrong_fcc",
        )
        assert "model" in _codes(_check_profiles(members))

    def test_non_pinn_method_blocks(self):
        members = _trio()
        members[1] = _profile(
            "JCFIT_A356_001", seed=43,
            method_uri=METHOD_SIMPLIFIED_FIT, training_config=None,
        )
        issues = _check_profiles(members)
        assert "method" in _codes(issues)
        # The missing TrainingConfig on a Fit run must NOT double-report
        # as a hyperparameter blocker — the method blocker owns it.
        assert "no-hyperparameters" not in _codes(issues)

    def test_nested_ensemble_blocks(self):
        members = _trio()
        members[2] = _profile(
            "JCPINN_A356_Ensemble_001", seed=44, is_ensemble=True,
        )
        assert "nested-ensemble" in _codes(_check_profiles(members))

    def test_mixed_architecture_blocks(self):
        members = _trio()
        members[1] = _profile(
            "JCPINN_A356_002", seed=43, cfg={"branch_dims": (32, 32)},
        )
        assert "architecture" in _codes(_check_profiles(members))

    def test_mixed_fixed_params_blocks(self):
        members = _trio()
        members[1] = _profile(
            "JCPINN_A356_002", seed=43, cfg={"fixed_params": {"m": 1.0}},
        )
        assert "fixed-params" in _codes(_check_profiles(members))

    def test_identical_fixed_params_do_not_block(self):
        members = _trio(cfg={"fixed_params": {"m": 1.0}})
        assert "fixed-params" not in _codes(_check_profiles(members))

    def test_missing_checkpoints_block(self):
        members = _trio()
        members[0] = _profile(available_stages=())
        assert "no-checkpoint" in _codes(_check_profiles(members))

    def test_missing_hyperparameters_on_pinn_blocks(self):
        members = _trio()
        members[2] = _profile(
            "JCPINN_A356_003", seed=44, training_config=None,
        )
        assert "no-hyperparameters" in _codes(_check_profiles(members))


# ===========================================================================
# Rule matrix — warnings
# ===========================================================================

class TestWarnings:

    def test_config_divergence_warns_and_names_fields(self):
        members = _trio()
        members[1] = _profile(
            "JCPINN_A356_002", seed=43,
            cfg={"max_epochs": 4000, "lambda_phys": 0.5},
        )
        issues = _check_profiles(members)
        warning = next(i for i in issues if i.code == "config")
        assert warning.severity == "warning"
        assert "max_epochs" in warning.message
        assert "lambda_phys" in warning.message
        assert not [i for i in issues if i.severity == "blocker"]

    def test_seed_difference_alone_is_not_config_divergence(self):
        issues = _check_profiles(_trio())
        assert "config" not in _codes(issues)

    def test_dataset_difference_warns(self):
        members = _trio()
        members[2] = _profile(
            "JCPINN_A356_003", seed=44, test_ids=("T1", "T2"),
        )
        issues = _check_profiles(members)
        warning = next(i for i in issues if i.code == "dataset")
        assert warning.severity == "warning"
        assert "union" in warning.message

    def test_unknown_dataset_warns_separately(self):
        members = _trio()
        members[0] = _profile(test_ids=())
        assert "dataset-unknown" in _codes(_check_profiles(members))

    def test_mixed_snapshot_stages_warn(self):
        members = _trio()
        members[1] = _profile(
            "JCPINN_A356_002", seed=43, snapshot_stage="final",
        )
        assert "snapshot-stage" in _codes(_check_profiles(members))

    def test_duplicate_seed_same_config_warns(self):
        members = _trio()
        members[1] = _profile("JCPINN_A356_002", seed=42)
        assert "duplicate-seed" in _codes(_check_profiles(members))

    def test_duplicate_seed_different_config_does_not_warn(self):
        members = _trio()
        members[1] = _profile(
            "JCPINN_A356_002", seed=42, cfg={"max_epochs": 4000},
        )
        codes = _codes(_check_profiles(members))
        assert "duplicate-seed" not in codes
        assert "config" in codes

    def test_tstar_ref_mismatch_warns(self):
        members = _trio()
        members[2] = _profile(
            "JCPINN_A356_003", seed=44, surface_tstar_ref=None,
        )
        assert "tstar-ref" in _codes(_check_profiles(members))


# ===========================================================================
# Report helpers
# ===========================================================================

class TestReport:

    def test_ok_requires_no_blockers_but_tolerates_warnings(self):
        report = EligibilityReport(
            profiles=_trio(),
            issues=[EligibilityIssue("warning", "config", "diverged")],
        )
        assert report.ok
        assert report.warnings and not report.blockers

    def test_shared_stages_intersects_members(self):
        report = EligibilityReport(profiles=[
            _profile(available_stages=("best_clean", "final")),
            _profile("JCPINN_A356_002", seed=43,
                     available_stages=("final",)),
            _profile("JCPINN_A356_003", seed=44,
                     available_stages=("best_clean", "final")),
        ])
        assert report.shared_stages() == ["final"]

    def test_shared_stages_empty_without_profiles(self):
        assert EligibilityReport().shared_stages() == []


# ===========================================================================
# On-disk integration
# ===========================================================================

def _write_run_folder(
    root: Path,
    run_name: str,
    *,
    material_uri: str = f"{DYN_NS}A356",
    bounds_uri: str = f"{DYN_NS}JC_Bounds_A356_001",
    branch_dims: str = "16,16",
    seed: int = 42,
    test_ids: tuple[str, ...] = ("T1", "T2", "T3"),
    export_snapshot: str = "best_clean",
    checkpoint_stages: tuple[str, ...] = ("final", "best_clean"),
) -> Path:
    """Write the minimal artefact set the profiler reads."""
    run_dir = root / "single_seed" / run_name
    run_dir.mkdir(parents=True)

    g = Graph()
    activity = URIRef(f"{DYN_NS}{run_name}_CalibActivity")
    g.add((activity, RDF.type, URIRef(f"{DYN_NS}JCCalibrationActivity")))
    g.add((activity, RDF.type, OWL.NamedIndividual))
    g.add((activity, URIRef(f"{DYN_NS}hasMethod"), URIRef(f"{DYN_NS}PINN")))
    g.add((activity, URIRef(f"{DYN_NS}usedJCBounds"), URIRef(bounds_uri)))
    cfg = BNode()
    g.add((activity, URIRef(f"{DYN_NS}hasCalibrationConfig"), cfg))
    g.add((cfg, URIRef(f"{DYN_NS}hasExportSnapshot"),
           Literal(export_snapshot, datatype=XSD.string)))
    g.add((cfg, URIRef(f"{DYN_NS}hasSurfaceTstarRef"),
           Literal(0.04, datatype=XSD.double)))
    hp = BNode()
    g.add((activity, URIRef(f"{DYN_NS}hasHyperparameterConfig"), hp))
    g.add((hp, URIRef(f"{DYN_NS}hasBranchDims"),
           Literal(branch_dims, datatype=XSD.string)))
    g.add((hp, URIRef(f"{DYN_NS}hasSeed"),
           Literal(seed, datatype=XSD.integer)))
    g.serialize(
        destination=str(run_dir / f"{run_name}_calibration_activity.ttl"),
        format="turtle",
    )

    g = Graph()
    card = URIRef(f"{DYN_NS}{run_name}_CalibCard")
    g.add((card, RDF.type, URIRef(f"{DYN_NS}JCParameterCard")))
    g.add((card, URIRef(f"{DYN_NS}forMaterial"), URIRef(material_uri)))
    qv = BNode()
    g.add((card, URIRef(f"{DYN_NS}hasJCYieldStrength"), qv))
    g.add((qv, URIRef(f"{QUDT}numericValue"),
           Literal(350.0, datatype=XSD.double)))
    g.serialize(
        destination=str(run_dir / f"{run_name}_parameter_card.ttl"),
        format="turtle",
    )

    (run_dir / f"{run_name}_training_card.json").write_text(json.dumps({
        "seed": seed,
        "export_snapshot": export_snapshot,
        "tests": [{"test_id": t} for t in test_ids],
    }))

    for stage in checkpoint_stages:
        (run_dir / f"{run_name}_checkpoint_{stage}.pt").write_bytes(b"")
    return run_dir


class TestOnDisk:

    def test_profile_reads_run_folder(self, tmp_path):
        run_dir = _write_run_folder(tmp_path, "JCPINN_A356_001")
        profile = profile_member_run(run_dir)
        assert profile.run_name == "JCPINN_A356_001"
        assert profile.material_uri == f"{DYN_NS}A356"
        assert profile.bounds_uri == f"{DYN_NS}JC_Bounds_A356_001"
        assert profile.model_key == "johnson_cook"
        assert profile.method_uri == METHOD_PINN
        assert profile.seed == 42
        assert profile.snapshot_stage == "best_clean"
        assert profile.test_ids == ("T1", "T2", "T3")
        assert profile.surface_tstar_ref == pytest.approx(0.04)
        assert profile.training_config.branch_dims == (16, 16)
        assert profile.available_stages == ("best_clean", "final")
        assert not profile.is_ensemble

    def test_clean_trio_passes(self, tmp_path):
        dirs = [
            _write_run_folder(tmp_path, f"JCPINN_A356_00{i}", seed=41 + i)
            for i in (1, 2, 3)
        ]
        report = evaluate_ensemble_selection(dirs)
        assert report.ok
        assert report.warnings == []
        assert len(report.profiles) == 3
        assert report.shared_stages() == ["best_clean", "final"]

    def test_mixed_material_blocks_on_disk(self, tmp_path):
        dirs = [
            _write_run_folder(tmp_path, "JCPINN_A356_001", seed=42),
            _write_run_folder(tmp_path, "JCPINN_A356_002", seed=43),
            _write_run_folder(
                tmp_path, "JCPINN_SS316_001", seed=44,
                material_uri=f"{DYN_NS}SS316",
            ),
        ]
        report = evaluate_ensemble_selection(dirs)
        assert not report.ok
        assert "material" in _codes(report.blockers)

    def test_duplicate_selection_blocks(self, tmp_path):
        run = _write_run_folder(tmp_path, "JCPINN_A356_001")
        others = [
            _write_run_folder(tmp_path, "JCPINN_A356_002", seed=43),
            _write_run_folder(tmp_path, "JCPINN_A356_003", seed=44),
        ]
        report = evaluate_ensemble_selection([run, run, *others])
        assert "duplicate-run" in _codes(report.blockers)
        # The duplicate is dropped, three unique members remain.
        assert len(report.profiles) == 3

    def test_unreadable_folder_becomes_profile_error(self, tmp_path):
        empty = tmp_path / "single_seed" / "not_a_run"
        empty.mkdir(parents=True)
        others = [
            _write_run_folder(tmp_path, "JCPINN_A356_001", seed=42),
            _write_run_folder(tmp_path, "JCPINN_A356_002", seed=43),
        ]
        report = evaluate_ensemble_selection([*others, empty])
        assert "profile-error" in _codes(report.blockers)
        assert len(report.profiles) == 2
