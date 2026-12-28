"""Tests for moving an exported calibration run to a different sequence.

A renumber rewrites an identity token that the folder name, every
filename, and the ``dyn:<run>_Calib*`` URIs all share.  Two failure
modes make it worth pinning tightly:

- **Silent member substitution.**  An ensemble's ``prov:hadMember``
  names a card URI derived from a folder name.  Overwrite that folder
  with a different run and the link still resolves — to the wrong card.
  Nothing downstream can detect it, so the pre-flight refuses the move
  rather than warning about it.  The mirror case (moving a run that is
  *itself* a member) is allowed, because the referrer sweep retargets
  the link in the same pass; the tests pin both directions.
- **A parent link or a simulation that comes to name another run.**  A
  fork's card names its parent's card, a simulation the card it ran on.
  Give a run a card name such a link still holds, even one whose run is
  gone, and the link names the wrong card.  On 2026-08-28 a fork was
  renumbered into its own parent's slot and came to name itself as its
  parent; the pre-flight now refuses that slot.
- **Losing a run that was never selected for deletion.**  Freeing an
  occupied slot deletes its occupant.  The occupant is therefore moved
  *aside* first and only removed once the rename has succeeded, so a
  failed renumber cannot cost the user a second run.

The rename engine itself (``sync.reconcile``) is covered by
``tests/sync/test_reconcile.py``; these tests exercise the guards, the
ordering, and the post-move verification around it.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
    run_renumber as RR,
)
from dynamat.ontology.core.namespace_manager import NamespaceManager
from dynamat.ontology.query import ReferenceIndex

DYN = "https://dynamat.utep.edu/ontology#"
PROV = "http://www.w3.org/ns/prov#"

_CARD_TTL = """\
@prefix dyn: <{dyn}> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:{run}_CalibCard a dyn:JCParameterCard ;
    dyn:isActive {active} ;
    dyn:hasRunFolder "{run}" .
"""

_ACTIVITY_TTL = """\
@prefix dyn: <{dyn}> .

dyn:{run}_CalibActivity a dyn:JCCalibrationActivity ;
    dyn:hasParameterCard dyn:{run}_CalibCard .
"""

_ENSEMBLE_TTL = """\
@prefix dyn: <{dyn}> .
@prefix prov: <{prov}> .

dyn:{ens}_CalibCard a dyn:JCParameterCard ;
    prov:hadMember {members} .
"""


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def om():
    """Ontology-manager stub carrying the real namespace resolver.

    A ``MagicMock`` will not do: ``check_renumberable`` compares the
    resolved moved-card URI against each referrer's ``target_uri`` to
    decide which of the two membership questions a hit answers, and a
    mock returns one shared sentinel for every call — every hit would
    look like both.

    ``get_reference_index`` hands the ``prov:hadMember`` guard a real
    :class:`ReferenceIndex` over the roots it asks for.  A fresh index
    per call (rather than the manager's shared registry) keeps each
    lookup independent of the last; the index re-stats the tree on every
    lookup anyway, so sharing would change cost, not answers.
    """
    return SimpleNamespace(
        namespace_manager=NamespaceManager(),
        get_reference_index=lambda roots: ReferenceIndex(roots),
    )


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A calibration root with one material, wired as the only data root.

    Returns the ``single_seed/`` directory.  Both modules that read the
    roots — this one and the reference guard it calls — are pointed at
    the tmp tree, as is ``safe_delete_path``'s guard, so the real delete
    runs instead of a stub.
    """
    root = tmp_path / "calibration"
    single = root / "SS316" / "single_seed"
    single.mkdir(parents=True)
    (root / "SS316" / "ensemble").mkdir()

    fake_config = SimpleNamespace(
        calibration_roots=lambda: (root,),
        specimen_roots=lambda: (tmp_path / "specimens",),
        batches_roots=lambda: (tmp_path / "batches",),
    )
    monkeypatch.setattr(RR, "config", fake_config)
    monkeypatch.setattr(
        "dynamat.ontology.query.reference_check.config", fake_config,
    )
    monkeypatch.setattr(
        "dynamat.gui.parsers.rdf_core._resolved_data_roots",
        lambda: (tmp_path.resolve(),),
    )
    monkeypatch.setattr(
        "dynamat.sync.reconcile.referrer_roots",
        lambda data_root=None: (
            root, tmp_path / "specimens", tmp_path / "batches", tmp_path / "individuals",
        ),
    )
    return single


def _make_run(single: Path, name: str, *, active: str = "false") -> Path:
    """Write a minimal but realistic single-seed run folder."""
    run = single / name
    (run / "logs").mkdir(parents=True)
    (run / f"{name}_parameter_card.ttl").write_text(
        _CARD_TTL.format(dyn=DYN, run=name, active=active), encoding="utf-8",
    )
    (run / f"{name}_calibration_activity.ttl").write_text(
        _ACTIVITY_TTL.format(dyn=DYN, run=name), encoding="utf-8",
    )
    (run / f"{name}_training_card.json").write_text(
        '{"run_name": "%s"}' % name, encoding="utf-8",
    )
    (run / f"{name}_checkpoint_final.pt").write_bytes(b"weights")
    (run / "logs" / "epoch_metrics.csv").write_text("epoch,loss\n1,0.5\n")
    return run


def _set_parent(run: Path, parent: str) -> None:
    """Make *run*'s card a fork of *parent*'s, as the Fork / Continue writer does."""
    card = run / f"{run.name}_parameter_card.ttl"
    card.write_text(
        card.read_text(encoding="utf-8")
        + f"\n@prefix prov: <{PROV}> .\n"
        f"dyn:{run.name}_CalibCard prov:wasDerivedFrom dyn:{parent}_CalibCard .\n",
        encoding="utf-8",
    )


def _make_simulations(tmp_path: Path, card_run: str, count: int) -> list[str]:
    """Write *count* simulation records that ran on *card_run*'s card."""
    names = []
    for i in range(1, count + 1):
        name = f"DYNML_SS316_0040_SimRun_{i:03d}"
        folder = tmp_path / "specimens" / "DYNML-SS316-0040" / name.replace("_", "-", 2)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.ttl").write_text(
            f"@prefix dyn: <{DYN}> .\n@prefix prov: <{PROV}> .\n\n"
            f"dyn:{name} a dyn:SHPBSimulationActivity ;\n"
            f"    prov:used dyn:{card_run}_CalibCard .\n",
            encoding="utf-8",
        )
        names.append(name)
    return names


def _make_ensemble(single: Path, name: str, members: list[str]) -> Path:
    """Write an ensemble card that aggregates *members* by card URI."""
    ens = single.parent / "ensemble" / name
    ens.mkdir(parents=True)
    (ens / f"{name}_parameter_card.ttl").write_text(
        _ENSEMBLE_TTL.format(
            dyn=DYN, prov=PROV, ens=name,
            members=", ".join(f"dyn:{m}_CalibCard" for m in members),
        ),
        encoding="utf-8",
    )
    return ens


# ----------------------------------------------------------------------
# Pre-flight: refusals
# ----------------------------------------------------------------------

class TestBlockers:

    def test_missing_folder(self, tree, om):
        verdict = RR.check_renumberable(tree / "nope", 3, om)
        assert verdict.ok is False
        assert "not a directory" in verdict.blockers[0]

    def test_outside_calibration_root(self, tree, om, tmp_path):
        stray = tmp_path / "staging" / "JCPINN_SS316_287"
        stray.mkdir(parents=True)
        verdict = RR.check_renumberable(stray, 3, om)
        assert verdict.ok is False
        assert "calibration root" in verdict.blockers[0]

    def test_unparseable_run_name(self, tree, om):
        odd = tree / "not-a-run"
        odd.mkdir()
        verdict = RR.check_renumberable(odd, 3, om)
        assert verdict.ok is False
        assert "run-name scheme" in verdict.blockers[0]

    def test_ensemble_refused(self, tree, om):
        """An aggregate renumbers as a family; that is not wired."""
        ens = _make_ensemble(tree, "JCPINN_SS316_Ensemble_001", [])
        verdict = RR.check_renumberable(ens, 5, om)
        assert verdict.ok is False
        assert "ensemble" in verdict.blockers[0].lower()

    @pytest.mark.parametrize("sequence", [0, -1, 1000])
    def test_sequence_out_of_range(self, tree, om, sequence):
        run = _make_run(tree, "JCPINN_SS316_287")
        verdict = RR.check_renumberable(run, sequence, om)
        assert verdict.ok is False
        assert "3-digit range" in verdict.blockers[0]

    def test_same_sequence(self, tree, om):
        run = _make_run(tree, "JCPINN_SS316_287")
        verdict = RR.check_renumberable(run, 287, om)
        assert verdict.ok is False
        assert "already holds" in verdict.blockers[0]

    def test_occupant_is_an_ensemble_member(self, tree, om):
        """The rule the multi-delete enforces, applied to replacement.

        Overwriting slot 003 would leave the ensemble's hadMember
        resolving to run 287's card under run 003's URI.
        """
        _make_run(tree, "JCPINN_SS316_003")
        _make_ensemble(tree, "JCPINN_SS316_Ensemble_001", ["JCPINN_SS316_003"])
        run = _make_run(tree, "JCPINN_SS316_287")

        verdict = RR.check_renumberable(run, 3, om)
        assert verdict.ok is False
        assert "prov:hadMember" in verdict.blockers[0]
        assert "JCPINN_SS316_Ensemble_001_CalibCard" in verdict.blockers[0]

    def test_occupant_is_the_moved_runs_parent(self, tree, om):
        """The 2026-08-28 case: a fork moved into its own parent's slot.

        The occupant would be deleted and the fork's parent link, which
        the rename leaves alone, would name the fork's own card.
        """
        _make_run(tree, "JCPINN_SS316_029")
        fork = _make_run(tree, "JCPINN_SS316_037")
        _set_parent(fork, "JCPINN_SS316_029")

        verdict = RR.check_renumberable(fork, 29, om)
        assert verdict.ok is False
        assert verdict.blockers == [
            "Slot 029 holds JCPINN_SS316_029, whose card is still named by "
            "JCPINN_SS316_037's own parent link.  Moving JCPINN_SS316_037 there "
            "would give its card that name, and every such link would then "
            "point at it instead.  Pick another slot."
        ]

    def test_a_deleted_parents_number_stays_taken(self, tree, om):
        """A delete leaves the name behind; it still means the deleted run."""
        fork = _make_run(tree, "JCPINN_SS316_037")
        _set_parent(fork, "JCPINN_SS316_029")

        verdict = RR.check_renumberable(fork, 29, om)
        assert verdict.ok is False
        assert verdict.blockers[0].startswith(
            "JCPINN_SS316_029 is gone, but its card is still named by "
            "JCPINN_SS316_037's own parent link."
        )

    def test_occupant_is_another_runs_parent(self, tree, om):
        _make_run(tree, "JCPINN_SS316_003")
        _set_parent(_make_run(tree, "JCPINN_SS316_040"), "JCPINN_SS316_003")
        run = _make_run(tree, "JCPINN_SS316_287")

        verdict = RR.check_renumberable(run, 3, om)
        assert verdict.ok is False
        assert "the parent link of JCPINN_SS316_040_CalibCard" in verdict.blockers[0]

    def test_a_slot_held_by_an_activity_link_only_is_refused(self, tree, om):
        """Held as the allocator holds it: the activity counts, not the card alone."""
        fork = _make_run(tree, "JCPINN_SS316_037")
        informed = fork / "informed_by.ttl"
        informed.write_text(
            f"@prefix dyn: <{DYN}> .\n@prefix prov: <{PROV}> .\n\n"
            "dyn:JCPINN_SS316_037_CalibActivity prov:wasInformedBy "
            "dyn:JCPINN_SS316_029_CalibActivity .\n",
            encoding="utf-8",
        )
        run = _make_run(tree, "JCPINN_SS316_287")

        verdict = RR.check_renumberable(run, 29, om)
        assert verdict.ok is False
        assert verdict.blockers[0].startswith(
            "JCPINN_SS316_029 is gone, but it is still named by "
            "1 record (JCPINN_SS316_037/informed_by.ttl)."
        )

    @pytest.mark.parametrize(("count", "listed"), [
        (1, "1 run that used it (DYNML_SS316_0040_SimRun_001)"),
        (7, "7 runs that used it (DYNML_SS316_0040_SimRun_001, "
            "DYNML_SS316_0040_SimRun_002, DYNML_SS316_0040_SimRun_003, "
            "DYNML_SS316_0040_SimRun_004, DYNML_SS316_0040_SimRun_005 and 2 more)"),
    ])
    def test_occupant_a_simulation_ran_on(self, tree, om, tmp_path, count, listed):
        """A simulation would silently name the moved run's card as the one it ran on."""
        _make_run(tree, "JCPINN_SS316_003")
        _make_simulations(tmp_path, "JCPINN_SS316_003", count)
        run = _make_run(tree, "JCPINN_SS316_287")

        verdict = RR.check_renumberable(run, 3, om)
        assert verdict.ok is False
        assert f"still named by {listed}." in verdict.blockers[0]


# ----------------------------------------------------------------------
# Pre-flight: confirms
# ----------------------------------------------------------------------

class TestWarnings:

    def test_free_slot_has_no_warnings(self, tree, om):
        run = _make_run(tree, "JCPINN_SS316_287")
        verdict = RR.check_renumberable(run, 3, om)
        assert verdict.ok is True
        assert verdict.warnings == []
        assert verdict.occupant is None
        assert verdict.new_name == "JCPINN_SS316_003"
        assert verdict.new_dir == tree / "JCPINN_SS316_003"

    def test_occupied_slot_warns(self, tree, om):
        _make_run(tree, "JCPINN_SS316_003")
        run = _make_run(tree, "JCPINN_SS316_287")
        verdict = RR.check_renumberable(run, 3, om)
        assert verdict.ok is True
        assert verdict.occupant == tree / "JCPINN_SS316_003"
        assert "not empty" in verdict.warnings[0]

    def test_active_occupant_warns_twice(self, tree, om):
        _make_run(tree, "JCPINN_SS316_003", active="true")
        run = _make_run(tree, "JCPINN_SS316_287")
        verdict = RR.check_renumberable(run, 3, om)
        assert verdict.occupant_is_active is True
        assert len(verdict.warnings) == 2
        assert "active card" in verdict.warnings[1]

    def test_empty_target_folder_is_not_an_occupant(self, tree, om):
        """Nothing to lose, so nothing to confirm — but see the move test."""
        (tree / "JCPINN_SS316_003").mkdir()
        run = _make_run(tree, "JCPINN_SS316_287")
        verdict = RR.check_renumberable(run, 3, om)
        assert verdict.ok is True
        assert verdict.occupant is None
        assert verdict.warnings == []

    def test_moved_run_that_is_a_parent_is_allowed(self, tree, om):
        """A parent may move: the referrer sweep takes its forks' links along."""
        run = _make_run(tree, "JCPINN_SS316_287")
        _set_parent(_make_run(tree, "JCPINN_SS316_300"), "JCPINN_SS316_287")
        verdict = RR.check_renumberable(run, 3, om)
        assert verdict.ok is True
        assert verdict.blockers == []

    def test_moved_run_that_is_a_member_is_allowed(self, tree, om):
        """The mirror of the refusal: the link is retargeted, not broken."""
        run = _make_run(tree, "JCPINN_SS316_287")
        _make_ensemble(tree, "JCPINN_SS316_Ensemble_001", ["JCPINN_SS316_287"])
        verdict = RR.check_renumberable(run, 3, om)
        assert verdict.ok is True
        assert verdict.member_of == ["JCPINN_SS316_Ensemble_001_CalibCard"]
        assert "retargeted" in verdict.warnings[0]

    def test_every_record_naming_the_run_is_listed(self, tree, om, tmp_path):
        run = _make_run(tree, "JCPINN_SS316_287")
        _make_simulations(tmp_path, "JCPINN_SS316_287", 7)
        fork = _make_run(tree, "JCPINN_SS316_300")
        _set_parent(fork, "JCPINN_SS316_287")

        verdict = RR.check_renumberable(run, 3, om)
        assert verdict.ok is True
        assert len(verdict.referrers) == 8
        assert fork / "JCPINN_SS316_300_parameter_card.ttl" in verdict.referrers
        warning, = verdict.warnings
        assert warning.startswith(
            "Records outside JCPINN_SS316_287 that name it, each rewritten "
            "to name JCPINN_SS316_003: 8 records ("
        )
        assert warning.endswith(" and 3 more).")


# ----------------------------------------------------------------------
# The move
# ----------------------------------------------------------------------

class TestRenumberRun:

    def test_folder_files_and_uris_all_move(self, tree, om):
        run = _make_run(tree, "JCPINN_SS316_287")
        result = RR.renumber_run(run, 3, om)

        new = tree / "JCPINN_SS316_003"
        assert result.new_dir == new
        assert not run.exists()
        assert (new / "JCPINN_SS316_003_parameter_card.ttl").is_file()
        assert (new / "JCPINN_SS316_003_checkpoint_final.pt").is_file()
        card = (new / "JCPINN_SS316_003_parameter_card.ttl").read_text()
        assert "JCPINN_SS316_003_CalibCard" in card
        assert "287" not in card
        assert result.residual == []

    def test_json_content_follows(self, tree, om):
        run = _make_run(tree, "JCPINN_SS316_287")
        RR.renumber_run(run, 3, om)
        payload = (
            tree / "JCPINN_SS316_003" / "JCPINN_SS316_003_training_card.json"
        ).read_text()
        assert '"JCPINN_SS316_003"' in payload

    def test_forks_parent_link_follows_the_parent(self, tree, om):
        run = _make_run(tree, "JCPINN_SS316_287")
        fork = _make_run(tree, "JCPINN_SS316_300")
        _set_parent(fork, "JCPINN_SS316_287")
        RR.renumber_run(run, 3, om)

        card = (fork / "JCPINN_SS316_300_parameter_card.ttl").read_text()
        assert "prov:wasDerivedFrom dyn:JCPINN_SS316_003_CalibCard" in card
        assert "287" not in card

    def test_a_record_left_naming_the_old_run_is_reported(
        self, tree, om, tmp_path, monkeypatch,
    ):
        run = _make_run(tree, "JCPINN_SS316_287")
        _make_simulations(tmp_path, "JCPINN_SS316_287", 1)
        verdict = RR.check_renumberable(run, 3, om)
        monkeypatch.setattr("dynamat.sync.reconcile.rewrite_referrers", lambda *a, **k: [])

        result = RR.renumber_run(run, 3, om, verdict=verdict)
        assert result.stale == verdict.referrers
        assert result.residual == []

    def test_nothing_left_naming_the_old_run(self, tree, om, tmp_path):
        run = _make_run(tree, "JCPINN_SS316_287")
        _make_simulations(tmp_path, "JCPINN_SS316_287", 2)
        result = RR.renumber_run(run, 3, om)
        assert len(result.referrers) == 2 and result.stale == []

    def test_ensemble_member_link_is_retargeted(self, tree, om):
        run = _make_run(tree, "JCPINN_SS316_287")
        ens = _make_ensemble(
            tree, "JCPINN_SS316_Ensemble_001", ["JCPINN_SS316_287"],
        )
        result = RR.renumber_run(run, 3, om)

        card = (ens / "JCPINN_SS316_Ensemble_001_parameter_card.ttl").read_text()
        assert "JCPINN_SS316_003_CalibCard" in card
        assert "JCPINN_SS316_287" not in card
        assert result.referrers

    def test_occupant_is_deleted(self, tree, om):
        doomed = _make_run(tree, "JCPINN_SS316_003")
        (doomed / "marker.txt").write_text("gone soon")
        run = _make_run(tree, "JCPINN_SS316_287")

        result = RR.renumber_run(run, 3, om)
        assert result.replaced == doomed
        assert not (tree / "JCPINN_SS316_003" / "marker.txt").exists()
        assert (
            tree / "JCPINN_SS316_003" / "JCPINN_SS316_003_checkpoint_final.pt"
        ).read_bytes() == b"weights"
        # No scratch folder left behind by the move-aside.
        assert [p.name for p in tree.iterdir()] == ["JCPINN_SS316_003"]

    def test_empty_target_folder_is_cleared(self, tree, om):
        """An empty dir raises no warning but still blocks Path.rename."""
        (tree / "JCPINN_SS316_003").mkdir()
        run = _make_run(tree, "JCPINN_SS316_287")
        RR.renumber_run(run, 3, om)
        assert (
            tree / "JCPINN_SS316_003" / "JCPINN_SS316_003_parameter_card.ttl"
        ).is_file()

    def test_failed_rename_restores_the_occupant(self, tree, om, monkeypatch):
        """A run the user never selected for deletion must survive a crash."""
        doomed = _make_run(tree, "JCPINN_SS316_003")
        (doomed / "marker.txt").write_text("must survive")
        run = _make_run(tree, "JCPINN_SS316_287")

        def _boom(*_a, **_k):
            raise OSError("checkpoint locked")

        monkeypatch.setattr(
            "dynamat.sync.reconcile.rename_calibration_run", _boom,
        )
        with pytest.raises(OSError):
            RR.renumber_run(run, 3, om)

        assert (tree / "JCPINN_SS316_003" / "marker.txt").read_text() == (
            "must survive"
        )
        assert run.is_dir()
        assert not (tree / "JCPINN_SS316_003__replaced").exists()

    def test_blocked_verdict_raises_without_touching_disk(self, tree, om):
        _make_run(tree, "JCPINN_SS316_003")
        _make_ensemble(tree, "JCPINN_SS316_Ensemble_001", ["JCPINN_SS316_003"])
        run = _make_run(tree, "JCPINN_SS316_287")

        with pytest.raises(RR.RenumberBlocked) as exc:
            RR.renumber_run(run, 3, om)
        assert exc.value.verdict.ok is False
        assert run.is_dir()
        assert (tree / "JCPINN_SS316_003").is_dir()

    def test_supplied_verdict_is_not_rescanned(self, tree, om, monkeypatch):
        """The page passes the verdict it already showed the user."""
        run = _make_run(tree, "JCPINN_SS316_287")
        verdict = RR.check_renumberable(run, 3, om)

        calls = []
        monkeypatch.setattr(
            RR, "check_renumberable",
            lambda *a, **k: calls.append(a) or verdict,
        )
        RR.renumber_run(run, 3, om, verdict=verdict)
        assert calls == []


class TestResidualSweep:

    def test_csv_content_is_reported_as_a_name_hit_only(self, tree, om):
        """The engine renames CSV files but does not rewrite their text.

        Pinning the documented limit: a CSV whose *name* carried the
        token is renamed, and its body — which the engine never claimed
        to touch — is not swept, so it raises no false residual.
        """
        run = _make_run(tree, "JCPINN_SS316_287")
        (run / "logs" / "JCPINN_SS316_287_diagnostics.csv").write_text(
            "run,loss\nJCPINN_SS316_287,0.1\n", encoding="utf-8",
        )
        result = RR.renumber_run(run, 3, om)

        renamed = (
            tree / "JCPINN_SS316_003" / "logs"
            / "JCPINN_SS316_003_diagnostics.csv"
        )
        assert renamed.is_file()
        assert "JCPINN_SS316_287" in renamed.read_text()
        assert result.residual == []

    def test_stale_ttl_token_is_reported(self, tree, om, monkeypatch):
        """A rewrite that silently missed a file must not read as success."""
        run = _make_run(tree, "JCPINN_SS316_287")

        def _rename_then_poison(run_dir, old, new):
            from dynamat.sync.reconcile import _rename_bundle
            new_dir = _rename_bundle(Path(run_dir), [(old, new)])
            (new_dir / "leftover.ttl").write_text(
                f"# {old}\n", encoding="utf-8",
            )
            return new_dir

        monkeypatch.setattr(
            "dynamat.sync.reconcile.rename_calibration_run",
            _rename_then_poison,
        )
        result = RR.renumber_run(run, 3, om)
        assert result.residual == ["leftover.ttl"]
