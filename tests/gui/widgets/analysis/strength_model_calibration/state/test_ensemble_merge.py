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
from types import SimpleNamespace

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
        seed=1,
        snapshot_stage="final",
        # Conforming means fully conforming: a passed surface gate.
        # Gate-specific tests override to 0.0 (degenerate) or None
        # (pre-gate run).
        surface_gate=1.0,
        # Midpoint constitutive init — the default the runs carry.
        # Paired with the seed, this is what the duplicate-network
        # check keys on.
        random_constitutive_init=False,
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


def _trio(per_run=None):
    """Three conforming members with distinct seeds; *per_run* maps 1-3 to overrides."""
    per_run = per_run or {}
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

    def test_shared_seed_with_opposed_init_modes_merges(self, patched_reader):
        """One seed, midpoint vs random init — different networks.

        The pair that motivated keying on the mode: the constitutive
        parameters start at different vectors and every RNG draw after
        diverges, so the median is over genuinely distinct members.
        """
        runs = _trio()
        runs[2] = _identity(
            "JCPINN_SS316_003", seed=1, random_constitutive_init=True,
        )
        verdict = _check(patched_reader, runs)
        assert verdict.ok
        assert verdict.blockers == []

    def test_shared_seed_with_opposed_init_modes_warns(self, patched_reader):
        """Distinct, but sharing a weight init — correlated, so say so."""
        runs = _trio()
        runs[2] = _identity(
            "JCPINN_SS316_003", seed=1, random_constitutive_init=True,
        )
        verdict = _check(patched_reader, runs)
        assert any("correlated draws" in w for w in verdict.warnings)

    def test_same_seed_and_same_init_mode_still_blocks(self, patched_reader):
        """Keying on the pair must not open a hole for real duplicates."""
        runs = _trio()
        runs[2] = _identity(
            "JCPINN_SS316_003", seed=1, random_constitutive_init=False,
        )
        verdict = _check(patched_reader, runs)
        assert not verdict.ok
        assert any("Duplicate seed" in b for b in verdict.blockers)

    def test_blocked_duplicate_does_not_also_warn(self, patched_reader):
        """A repeat is one message, not a blocker plus a contradiction."""
        runs = _trio()
        runs[2] = _identity("JCPINN_SS316_003", seed=1)
        verdict = _check(patched_reader, runs)
        assert not any("correlated draws" in w for w in verdict.warnings)

    def test_unrecorded_init_mode_is_its_own_value(self, patched_reader):
        """``None`` (pre-predicate run) must not collapse into False.

        Treating an unrecorded mode as midpoint would silently merge a
        run whose init is unknown with one known to be midpoint, on the
        same seed — exactly the double-count the check exists to stop.
        """
        runs = _trio()
        runs[2] = _identity(
            "JCPINN_SS316_003", seed=1, random_constitutive_init=None,
        )
        verdict = _check(patched_reader, runs)
        assert verdict.ok
        assert any("correlated draws" in w for w in verdict.warnings)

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
        "degenerate": ({"surface_gate": 0.0}, "Degenerate member"),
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


class TestValidationSets:
    """Members may hold out different tests; the ensemble keeps the shared ones (H34)."""

    def test_different_sets_merge_without_an_override(self, patched_reader):
        runs = _trio({1: {"validation_test_uris": ("dyn:T4", "dyn:T5")},
                        2: {"validation_test_uris": ("dyn:T4",)},
                        3: {"validation_test_uris": ("dyn:T6", "dyn:T4")}})
        verdict = _check(patched_reader, runs)
        assert verdict.ok
        note = next(w for w in verdict.warnings if "hold out different tests" in w)
        assert "1 test(s) every member held out: T4." in note

    def test_no_shared_test_means_no_validation_set(self, patched_reader):
        runs = _trio({1: {"validation_test_uris": ("dyn:T4",)},
                        2: {"validation_test_uris": ("dyn:T5",)}})
        verdict = _check(patched_reader, runs)
        assert verdict.ok
        assert any("it has no validation set" in w for w in verdict.warnings)

    def test_one_set_shared_by_all_is_silent(self, patched_reader):
        runs = _trio({i: {"validation_test_uris": ("dyn:T4",)} for i in (1, 2, 3)})
        verdict = _check(patched_reader, runs)
        assert not any("hold out different tests" in w for w in verdict.warnings)

    @pytest.mark.parametrize("sets, shared", [
        ((("a", "b"), ("b", "a"), ("b",)), ["b"]),
        ((("a",), (), ("a",)), []),  # a member that held none out trained on a
        ((), []),
    ])
    def test_shared_tests(self, sets, shared):
        idents = [SimpleNamespace(validation_test_uris=s) for s in sets]
        assert EM._shared_validation_tests(idents) == shared


class TestSurfaceGateScreening:
    """The seed-screening contract: degenerates blocked, unknowns warned.

    A member whose card records ``dyn:SurfaceGateMetric = 0.0`` is a
    failed optimisation — blocking it is what makes the ensemble's
    consensus and IQR mean something.  (The block/override mechanics
    are covered by the ``degenerate`` case in
    :class:`TestComparabilityBlockers`.)  A member with *no* gate
    record predates the gate: it warns without blocking, because the
    merge feature shipped against runs that carry no gate yet.
    """

    def test_missing_gate_warns_rather_than_blocks(self, patched_reader):
        runs = _trio()
        runs[2] = _identity("JCPINN_SS316_003", seed=3, surface_gate=None)
        verdict = _check(patched_reader, runs)
        assert verdict.ok
        assert any(
            "No surface-gate record" in w and "JCPINN_SS316_003" in w
            for w in verdict.warnings
        )

    def test_degenerate_blocker_names_the_failing_member(self, patched_reader):
        runs = _trio()
        runs[1] = _identity("JCPINN_SS316_002", seed=2, surface_gate=0.0)
        verdict = _check(patched_reader, runs)
        assert not verdict.ok
        assert any(
            "JCPINN_SS316_002" in b and "SurfaceGateMetric" in b
            for b in verdict.blockers
        )

    def test_all_passed_gates_raise_nothing(self, patched_reader):
        verdict = _check(patched_reader, _trio())
        assert verdict.ok
        assert not any("surface" in w.lower() for w in verdict.warnings)


class TestInputFileVersions:
    """Members that read different versions of a test's file: said, never a blocker."""

    FILE = "https://dynamat.utep.edu/ontology#DYNML_SS316_0001_SHPBTest_processed_csv"

    @pytest.mark.parametrize("last, warned", [("b", True), ("a", False), (None, False)])
    def test_versions(self, patched_reader, last, warned):
        files = [((self.FILE, c * 64),) if c else () for c in ("a", "a", last)]
        runs = [_identity(f"JCPINN_SS316_00{i}", seed=i, used_files=f) for i, f in enumerate(files, 1)]
        verdict = _check(patched_reader, runs)
        assert verdict.ok
        assert [w for w in verdict.warnings if "input files changed" in w] == (
            ["1 of 1 input files changed between the members' runs: "
             "they were not all trained on the same curves."] if warned else [])

    @pytest.mark.parametrize("last, warned", [("b", True), ("a", False)])
    def test_versions_by_name(self, patched_reader, last, warned):
        """A file is named after its version since 2026-12-19; the first member predates it."""
        files = [((self.FILE, "a" * 64),)]
        files += [((f"{self.FILE}_{c * 8}", c * 64),) for c in ("a", last)]
        runs = [_identity(f"JCPINN_SS316_00{i}", seed=i, used_files=f) for i, f in enumerate(files, 1)]
        verdict = _check(patched_reader, runs)
        assert any("1 of 1 input files changed" in w for w in verdict.warnings) is warned


class TestRecordedBoundsChecksum:
    """``read_run_identity`` reads the bounds card checksum a run recorded."""

    def _run(self, tmp_path, ontology_manager, digests):
        from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter

        dyn = "https://dynamat.utep.edu/ontology#"
        run = tmp_path / "JCPINN_SS316_001"
        run.mkdir()
        writer = CalibrationTTLWriter(ontology_manager)
        writer.write_activity(
            {"created_by": "dyn:User_A", "activity_id": "JCPINN_SS316_001_CalibActivity",
             "method": "PINN", "material_uri": "dyn:SS316",
             "card_uri": "dyn:JCPINN_SS316_001_CalibCard",
             "bounds_uri": f"{dyn}SS316_Bounds_001", "bounds_digests": digests},
            run / "JCPINN_SS316_001_calibration_activity.ttl")
        writer.write_parameter_card(
            {"created_by": "dyn:User_A", "card_id": "JCPINN_SS316_001_CalibCard",
             "material_uri": "dyn:SS316", "activity_uri": "dyn:JCPINN_SS316_001_CalibActivity",
             "jc_params": {"A": 300.0, "B": 900.0, "n": 0.5, "C": 0.02, "m": 1.0}},
            run / "JCPINN_SS316_001_parameter_card.ttl")
        return run

    @pytest.mark.parametrize("digests", [
        {"https://dynamat.utep.edu/ontology#SS316_Bounds_001": "b7" * 32},
        {},     # a run written before card checksums were recorded
    ])
    def test_identity_holds_what_the_run_recorded(self, tmp_path, ontology_manager, digests):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            read_run_identity,
        )

        ident = read_run_identity(self._run(tmp_path, ontology_manager, digests))
        assert ident.bounds_uri == "https://dynamat.utep.edu/ontology#SS316_Bounds_001"
        assert dict(ident.bounds_digests) == digests
        # A card is no test file.
        assert ident.used_files == ()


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


class TestMergedSelection:
    """The ensemble records what its members do: how the tests were chosen, the bounds card."""

    @pytest.fixture
    def merge(self, patched_reader, monkeypatch, tmp_path):
        """``merge(runs)`` merges up to the runner and returns its keywords."""
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            _run_folder_loader as L,
        )
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
            CalibrationState,
        )
        from dynamat.models.calibration.pinn.ensemble import runner as R

        member = CalibrationState(
            calibration_config_form_data={"dyn:hasStressDropFraction": 0.9},
            quality_measurement_criteria={"dyn:CCCMetric": (">=", 0.9)},
            batch_uris=["dyn:BATCH_A"], excluded_test_uris=["dyn:T3"],
            validation_test_uris=["dyn:T4", "dyn:T5"],
        )
        member.dataset = _Dataset()
        seeds = [SimpleNamespace(seed=i, label=f"s{i}", snapshot_stage="final") for i in range(3)]
        monkeypatch.setattr(CalibrationState, "from_run_folder", lambda *_a: member)
        monkeypatch.setattr(L, "_ctx_from_dataset", lambda _dataset: None)
        monkeypatch.setattr(L, "_reconstruct_seed_results", lambda *_a: seeds)
        seen = {}

        class Stop(Exception):
            pass

        def runner(*_args, **kwargs):
            seen.update(kwargs)
            raise Stop

        monkeypatch.setattr(R, "EnsembleRunner", runner)

        def merge(runs):
            for ident in runs:
                patched_reader[ident.run_name] = ident
            with pytest.raises(Stop):
                EM.merge_runs_into_ensemble(
                    [i.run_dir for i in runs], ontology_manager=None, allow_mismatch=True,
                    created_by="dyn:User_A", destination=tmp_path / "ensemble",
                )
            seen["member"] = member
            return seen

        return merge

    @pytest.mark.parametrize("recorded, linked", [
        (("A", "A", "A"), ["A"]),
        (("A", "B", "A"), ["A", "B"]),
        ((None, None, None), []),
        ((None, "B", "B"), ["B"]),
    ])
    def test_bounds_cards_are_the_members_own(self, merge, recorded, linked):
        # Not the dataset's card, which is the first member's or, where that
        # member recorded none, whatever resolves today.
        runs = [_identity(f"JCPINN_SS316_00{i}", seed=i, bounds_uri=card and f"dyn:{card}")
                for i, card in enumerate(recorded, 1)]
        assert merge(runs)["bounds_uris"] == [f"dyn:{card}" for card in linked]

    @pytest.mark.parametrize("recorded, digests", [
        ((("A", "a"), ("A", "a"), ("A", "a")), {"A": "a"}),
        # The card changed between two members' runs: no one checksum.
        ((("A", "a"), ("A", "b"), ("A", "a")), {}),
        # One member read it before checksums were recorded.
        ((("A", "a"), ("A", None), ("A", "a")), {}),
        ((("A", "a"), ("B", "b"), ("A", "a")), {"A": "a", "B": "b"}),
        ((("A", "a"), ("B", None), ("A", "a")), {"A": "a"}),
    ])
    def test_bounds_checksums_are_the_ones_the_members_agree_on(self, merge, recorded, digests):
        runs = [_identity(f"JCPINN_SS316_00{i}", seed=i, bounds_uri=f"dyn:{card}",
                          bounds_digests=((f"dyn:{card}", digest),) if digest else ())
                for i, (card, digest) in enumerate(recorded, 1)]
        assert merge(runs)["bounds_digests"] == {f"dyn:{c}": d for c, d in digests.items()}

    def test_gates_batches_exclusions_and_validation_set_reach_the_writer(self, merge):
        held = {i: {"validation_test_uris": ("dyn:T4", "dyn:T5")} for i in (1, 2, 3)}
        seen = merge(_trio(held))
        assert seen["calibration_config"] == {
            "dyn:hasStressDropFraction": 0.9,
            "quality_measurement_criteria": {"dyn:CCCMetric": (">=", 0.9)},
            "batch_uris": ["dyn:BATCH_A"], "excluded_test_uris": ["dyn:T3"],
            "validation_test_uris": ["dyn:T4", "dyn:T5"],
        }
        assert seen["member"].dataset.steps == []  # the member's dataset, unchanged

    def test_the_validation_set_narrows_to_the_shared_tests(self, merge):
        # The first member held out T4 and T5; another member trained on T5.
        seen = merge(_trio({1: {"validation_test_uris": ("dyn:T4", "dyn:T5")},
                              2: {"validation_test_uris": ("dyn:T4",)},
                              3: {"validation_test_uris": ("dyn:T4", "dyn:T6")}}))
        assert seen["calibration_config"]["validation_test_uris"] == ["dyn:T4"]
        # The dataset the runner records follows: T5 is back in training.
        assert seen["member"].dataset.steps == [
            ("as_loaded",), ("with_exclusions", ["dyn:T3"]),
            ("with_validation_set", ["dyn:T4"]),
        ]


class _Dataset:
    """Records the selection steps a merge applies to the member's dataset."""

    def __init__(self, steps=None):
        self.steps = steps if steps is not None else []

    @property
    def as_loaded(self):
        return _Dataset(self.steps + [("as_loaded",)])

    def with_exclusions(self, uris):
        return _Dataset(self.steps + [("with_exclusions", list(uris or ()))])

    def with_validation_set(self, uris):
        return _Dataset(self.steps + [("with_validation_set", list(uris or ()))])


class TestRequestedStage:

    def test_common_stage_wins(self):
        seeds = [type("S", (), {"snapshot_stage": "best_clean"})() for _ in range(3)]
        assert EM._requested_stage(seeds) == "best_clean"

    def test_mixed_stages_fall_back_to_final(self):
        stages = ["best_clean", "final", "best_clean"]
        seeds = [type("S", (), {"snapshot_stage": s})() for s in stages]
        assert EM._requested_stage(seeds) == "final"


class TestWriteEnsembleSurfaces:
    """The merge's ensemble-surface artefact (`surfaces/` at the root).

    Stubs stand in for the member networks (differentiable planes, so
    the full four-CSV generation including autograd sensitivity runs)
    and for the dataset; the aggregation math itself is pinned in
    ``tests/models/calibration/pinn/assessment/test_surfaces.py`` —
    here the contract is the *wiring*: aggregated subset only, sidecar
    marked, pinned T*_ref honoured, failure swallowed.
    """

    class _PlaneNet:
        """Differentiable plane; no normalization box (sidecar-None path)."""

        def __init__(self, offset):
            self.offset = float(offset)

        def eval(self):
            return self

        def __call__(self, eps, edot, Ts):
            return self.offset + 10.0 * eps + 0.001 * edot + 5.0 * Ts

        def get_normalization(self):
            raise RuntimeError("no box")

    def _pieces(self, n=3, aggregated=None):
        pytest.importorskip("torch")
        seed_results = [
            type("SR", (), {
                "training_result": type("TR", (), {
                    "network": self._PlaneNet(100.0 * (i + 1)),
                })(),
            })()
            for i in range(n)
        ]
        ensemble_result = type("ER", (), {
            "aggregated_seed_indices": (
                aggregated if aggregated is not None else list(range(n))
            ),
            "consensus_params": {
                "A": 300.0, "B": 100.0, "n": 0.5, "C": 0.01, "m": 1.0,
            },
            "effective_snapshot_stage": lambda self: "best_clean",
        })()
        dataset = type("DS", (), {
            "strain_range": (0.0, 0.4),
            "strain_rate_range": (1000.0, 3000.0),
            "T_star_range": (0.0, 0.08),
            "elastic_modulus": None,
        })()
        return seed_results, ensemble_result, dataset

    def test_writes_the_four_csvs_and_marked_sidecar(self, tmp_path):
        import json

        from dynamat.models.constitutive import JOHNSON_COOK

        seed_results, ensemble_result, dataset = self._pieces()
        EM._write_ensemble_surfaces(
            tmp_path, seed_results, ensemble_result, dataset,
            JOHNSON_COOK, None, 0.04,
        )
        surf = tmp_path / "surfaces"
        for name in (
            "sigma_vs_eps.csv", "sigma_vs_edot.csv",
            "residual_surface.csv", "sensitivity.csv",
        ):
            assert (surf / name).exists(), name
        with open(surf / "surface_domain.json", encoding="utf-8") as f:
            payload = json.load(f)
        assert payload["ensemble_size"] == 3
        assert payload["stage"] == "best_clean"

    def test_aggregates_the_stage_matched_subset_only(self, tmp_path):
        import json

        from dynamat.models.constitutive import JOHNSON_COOK

        seed_results, ensemble_result, dataset = self._pieces(
            n=4, aggregated=[0, 1, 3],
        )
        EM._write_ensemble_surfaces(
            tmp_path, seed_results, ensemble_result, dataset,
            JOHNSON_COOK, None, 0.04,
        )
        with open(
            tmp_path / "surfaces" / "surface_domain.json", encoding="utf-8",
        ) as f:
            assert json.load(f)["ensemble_size"] == 3

    def test_tstar_ref_reaches_the_sidecar(self, tmp_path):
        """The caller-resolved reference is what the CSVs describe."""
        import json

        from dynamat.models.constitutive import JOHNSON_COOK

        seed_results, ensemble_result, dataset = self._pieces()
        EM._write_ensemble_surfaces(
            tmp_path, seed_results, ensemble_result, dataset,
            JOHNSON_COOK, None, 0.033,
        )
        with open(
            tmp_path / "surfaces" / "surface_domain.json", encoding="utf-8",
        ) as f:
            assert json.load(f)["tstar_ref"] == pytest.approx(0.033)

    def test_failure_is_swallowed_not_raised(self, tmp_path):
        """A broken dataset must not fail the merge — surfaces are a
        diagnostic the page can regenerate; the TTL/CSV artefacts are
        the deliverable."""
        seed_results, ensemble_result, _ = self._pieces()
        broken_dataset = object()  # no strain_range → AttributeError inside
        EM._write_ensemble_surfaces(
            tmp_path, seed_results, ensemble_result, broken_dataset,
            None, None, 0.04,
        )
        assert not (tmp_path / "surfaces").exists()


