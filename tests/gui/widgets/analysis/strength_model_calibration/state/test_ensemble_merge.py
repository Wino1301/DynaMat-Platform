"""Tests for the ensemble mergeability contract.

An ensemble is a median over independently trained networks. Merging
runs that were not trained comparably — different data, different
bounds, different material — produces a number that looks like a
consensus and is not one, and the resulting card is what the FEA deck
builder would consume. So the contract is the load-bearing part of the
merge, and these tests pin it directly on synthetic identities rather
than through the expensive reconstruction path.

The structural / comparability split is the contract's core: no
override may cross materials or models, but a knowing user may merge
across a bounds or dataset mismatch.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
    ensemble_merge as EM,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
    RunIdentity,
)


def _identity(name="JCPINN_SS316_001", **over) -> RunIdentity:
    """A conforming run identity; keyword args override single fields."""
    base = dict(
        run_dir=Path(f"/calib/SS316/single_seed/{name}"),
        run_name=name,
        material_uri="https://dynamat.utep.edu/ontology#SS316",
        model_key="johnson_cook",
        method_uri="https://dynamat.utep.edu/ontology#PINN",
        bounds_uri="https://dynamat.utep.edu/ontology#SS316_Bounds_001",
        batch_uris=("dyn:BATCH_A",),
        excluded_test_uris=(),
        qm_criteria=(("ccc", "0.9"),),
        qa_criteria=(),
        seed=1,
        snapshot_stage="final",
    )
    base.update(over)
    return RunIdentity(**base)


@pytest.fixture
def patched_reader(monkeypatch):
    """Route read_run_identity to a lookup over pre-built identities."""
    table: dict[str, RunIdentity] = {}

    def _fake(run_dir):
        key = Path(run_dir).name
        if key not in table:
            raise FileNotFoundError(f"no such run {key}")
        return table[key]

    monkeypatch.setattr(
        "dynamat.gui.widgets.analysis.strength_model_calibration.state."
        "_run_folder_loader.read_run_identity",
        _fake,
    )
    return table


def _check(patched_reader, identities, **kw):
    for ident in identities:
        patched_reader[ident.run_name] = ident
    return EM.check_mergeable([i.run_dir for i in identities], **kw)


def _trio(**per_run):
    """Three conforming members with distinct seeds."""
    return [
        _identity(f"JCPINN_SS316_00{i}", seed=i, **per_run.get(i, {}))
        for i in (1, 2, 3)
    ]


class TestConformingSet:

    def test_three_comparable_runs_merge(self, patched_reader):
        verdict = _check(patched_reader, _trio())
        assert verdict.ok
        assert verdict.blockers == []

    def test_identities_are_returned_for_reuse(self, patched_reader):
        verdict = _check(patched_reader, _trio())
        assert [i.run_name for i in verdict.identities] == [
            "JCPINN_SS316_001", "JCPINN_SS316_002", "JCPINN_SS316_003",
        ]


class TestStructuralBlockers:
    """Never overridable — the aggregation is undefined across these."""

    def test_two_runs_is_not_an_ensemble(self, patched_reader):
        runs = _trio()[:2]
        verdict = _check(patched_reader, runs)
        assert not verdict.ok
        assert any("at least 3" in b for b in verdict.blockers)

    def test_member_count_survives_the_override(self, patched_reader):
        verdict = _check(patched_reader, _trio()[:2], allow_mismatch=True)
        assert not verdict.ok

    def test_mixed_materials_blocked(self, patched_reader):
        runs = _trio()
        runs[2] = _identity("JCPINN_SS316_003", seed=3, material_uri="dyn:A356")
        verdict = _check(patched_reader, runs)
        assert not verdict.ok
        assert any("Mixed materials" in b for b in verdict.blockers)

    def test_mixed_materials_survive_the_override(self, patched_reader):
        runs = _trio()
        runs[2] = _identity("JCPINN_SS316_003", seed=3, material_uri="dyn:A356")
        verdict = _check(patched_reader, runs, allow_mismatch=True)
        assert not verdict.ok

    def test_mixed_models_blocked(self, patched_reader):
        runs = _trio()
        runs[2] = _identity(
            "ZAPINN_SS316_001", seed=3, model_key="zerilli_armstrong_fcc",
        )
        verdict = _check(patched_reader, runs)
        assert not verdict.ok
        assert any("Mixed constitutive models" in b for b in verdict.blockers)

    def test_mixed_models_survive_the_override(self, patched_reader):
        runs = _trio()
        runs[2] = _identity(
            "ZAPINN_SS316_001", seed=3, model_key="zerilli_armstrong_fcc",
        )
        assert not _check(patched_reader, runs, allow_mismatch=True).ok

    def test_duplicate_seeds_blocked(self, patched_reader):
        """The same network twice fakes agreement and shrinks the IQR."""
        runs = _trio()
        runs[2] = _identity("JCPINN_SS316_003", seed=1)
        verdict = _check(patched_reader, runs)
        assert not verdict.ok
        assert any("Duplicate seed" in b for b in verdict.blockers)

    def test_duplicate_seeds_survive_the_override(self, patched_reader):
        runs = _trio()
        runs[2] = _identity("JCPINN_SS316_003", seed=1)
        assert not _check(patched_reader, runs, allow_mismatch=True).ok

    def test_missing_seeds_warn_rather_than_block(self, patched_reader):
        runs = _trio()
        runs[2] = _identity("JCPINN_SS316_003", seed=None)
        verdict = _check(patched_reader, runs)
        assert verdict.ok
        assert any("no seed" in w for w in verdict.warnings)


class TestComparabilityBlockers:
    """Blocked by default, downgraded to warnings by the override."""

    CASES = {
        "method": ({"method_uri": "dyn:SimplifiedFit"}, "Mixed calibration methods"),
        "bounds": ({"bounds_uri": "dyn:Other_Bounds_002"}, "Mixed bounds cards"),
        "batches": ({"batch_uris": ("dyn:BATCH_B",)}, "Mixed dataset selections"),
        "excluded": ({"excluded_test_uris": ("dyn:T9",)}, "Mixed dataset selections"),
        "gates": ({"qm_criteria": (("ccc", "0.5"),)}, "Mixed DQV"),
        "stage": ({"snapshot_stage": "best_clean"}, "Mixed snapshot stages"),
    }

    @pytest.mark.parametrize("key", list(CASES))
    def test_mismatch_blocks_by_default(self, patched_reader, key):
        over, fragment = self.CASES[key]
        runs = _trio()
        runs[2] = _identity("JCPINN_SS316_003", seed=3, **over)
        verdict = _check(patched_reader, runs)
        assert not verdict.ok
        assert any(fragment in b for b in verdict.blockers)

    @pytest.mark.parametrize("key", list(CASES))
    def test_override_downgrades_to_a_recorded_warning(self, patched_reader, key):
        over, fragment = self.CASES[key]
        runs = _trio()
        runs[2] = _identity("JCPINN_SS316_003", seed=3, **over)
        verdict = _check(patched_reader, runs, allow_mismatch=True)
        assert verdict.ok
        # The override must not silence the reason — the caller has to be
        # able to show what was waived.
        assert any(fragment in w for w in verdict.warnings)
        assert all(w.startswith("Override accepted:") or "no seed" in w
                   for w in verdict.warnings)


class TestUnreadableRuns:

    def test_unreadable_run_blocks_and_names_itself(self, patched_reader):
        runs = _trio()
        for ident in runs:
            patched_reader[ident.run_name] = ident
        paths = [i.run_dir for i in runs] + [Path("/calib/SS316/single_seed/GONE")]
        verdict = EM.check_mergeable(paths)
        assert not verdict.ok
        assert any("GONE" in b for b in verdict.blockers)

    def test_read_failure_short_circuits_the_comparisons(self, patched_reader):
        """A partial set would compare unlike things and mislead."""
        verdict = EM.check_mergeable([Path("/calib/SS316/single_seed/GONE")])
        assert not verdict.ok
        # Only the read failure, not a spurious "needs 3 members".
        assert len(verdict.blockers) == 1


class TestMergeBlockedException:

    def test_merge_raises_with_the_verdict_attached(self, patched_reader):
        runs = _trio()[:2]
        for ident in runs:
            patched_reader[ident.run_name] = ident
        with pytest.raises(EM.MergeBlocked) as excinfo:
            EM.merge_runs_into_ensemble(
                [i.run_dir for i in runs], ontology_manager=object(),
            )
        assert excinfo.value.verdict.blockers
        assert "at least 3" in str(excinfo.value)


class TestRequestedStage:

    def test_common_stage_wins(self):
        seeds = [type("S", (), {"snapshot_stage": "best_clean"})() for _ in range(3)]
        assert EM._requested_stage(seeds) == "best_clean"

    def test_mixed_stages_fall_back_to_final(self):
        stages = ["best_clean", "final", "best_clean"]
        seeds = [type("S", (), {"snapshot_stage": s})() for s in stages]
        assert EM._requested_stage(seeds) == "final"
