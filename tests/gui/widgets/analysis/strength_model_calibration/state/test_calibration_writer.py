"""Unit tests for dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer.

Pure helpers from the calibration export pipeline. Tests focus on:

- Path resolution (``resolve_calibration_destination`` +
  ``_material_slug`` + ``_next_run_sequence``) with ``tmp_path``.
- Dict builders (``_build_activity_data``, ``_build_card_data``,
  ``_build_json_data``, ``_build_optimizer_block``,
  ``_build_analysis_files``).
- Method-label dispatch (``_resolve_method_label``) +
  seed extraction (``_resolve_seed``).
- ``_copy_tree`` shutil wrapper.
- ``export_calibration_session`` ``ValueError`` paths (no training
  result, missing output_dir, vanished output_dir).

Validates that:
- ``_material_slug`` keeps alphanumerics + dash + underscore;
  collapses whitespace to underscore; drops everything else; falls
  back to ``"unknown"`` for None / empty / sanitised-empty input.
- ``_run_prefix`` builds the model-aware ``{model_abbrev}{method}``
  prefix: Johnson-Cook + PINN -> ``"JCPINN"``, ZA + PINN -> ``"ZAPINN"``,
  JC + SimplifiedFit -> ``"JCFIT"``; unknown method labels fall back to
  the PINN half (``"JCPINN"`` for the default JC model).
- ``_next_run_sequence`` returns 1 when the material directory
  doesn't exist; otherwise returns ``max(existing seq) + 1``;
  ignores directories with foreign prefixes or dates.
- a number a record still names (a simulation's card, a fork's parent
  activity, a literal) is never handed out, by the allocator, the
  destination resolver or the ensemble seed slots; it frees itself once
  no record names it; the scan stays in a scratch tree's own roots;
  ``records_holding_runs`` leaves out the runs' own files and the
  selection, ``describe_holding_records`` counts past five.
- ``resolve_calibration_destination`` builds
  ``<base>/<slug>/<prefix>_<YYYY-MM-DD>_<NNN>`` and the resulting
  path does NOT yet exist on disk.
- ``_resolve_method_label`` matches ``METHOD_PINN`` ->
  ``"PINN"``, ``METHOD_SIMPLIFIED_FIT`` -> ``"SimplifiedFit"``,
  unknown -> ``"PINN"`` with a warning.
- ``_resolve_seed`` returns ``config.seed`` (coerced to int) when
  present, 0 otherwise.
- ``_build_analysis_files`` returns three dicts referencing the
  documented filenames (calibration_activity.ttl, parameter_card.ttl,
  training_card.json).
- ``_copy_tree`` propagates source contents to the destination
  even when the destination directory pre-exists.
- ``export_calibration_session`` raises ``ValueError`` for the
  three documented bad-state preconditions.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    DYN_NS,
    METHOD_PINN,
    METHOD_SIMPLIFIED_FIT,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
    calibration_writer as cw,
)


# Calibration payload builders require a creator (review finding H8):
# ``_attach_entity_metadata`` raises without one. A placeholder URI;
# these tests inspect the payload, they do not validate it.
_CREATOR = "dyn:User_Test"


# ============================================================================
# _material_slug
# ============================================================================

class TestMaterialSlug:

    def test_alphanumeric_passes_through(self):
        assert cw._material_slug("SS316") == "SS316"

    def test_keeps_dash_and_underscore(self):
        assert cw._material_slug("Al-6061_T6") == "Al-6061_T6"

    def test_whitespace_collapsed_to_underscore(self):
        assert cw._material_slug("Al 6061 T6") == "Al_6061_T6"

    def test_drops_special_chars(self):
        assert cw._material_slug("Al/6061.T6!") == "Al6061T6"

    def test_none_returns_unknown(self):
        assert cw._material_slug(None) == "unknown"

    def test_empty_returns_unknown(self):
        assert cw._material_slug("") == "unknown"

    def test_only_special_chars_returns_unknown(self):
        assert cw._material_slug("!@#$%") == "unknown"


# ============================================================================
# _run_prefix — model-aware {model_abbrev}{method} (JCPINN / ZAPINN / JCFIT)
# ============================================================================

class TestRunPrefix:

    def test_jc_pinn(self):
        # No dataset → state.model defaults to Johnson-Cook (abbrev "JC").
        s = CalibrationState(method_uri=METHOD_PINN)
        assert cw._run_prefix(s) == "JCPINN"

    def test_jc_simplified_fit(self):
        s = CalibrationState(method_uri=METHOD_SIMPLIFIED_FIT)
        assert cw._run_prefix(s) == "JCFIT"

    def test_za_pinn(self):
        from types import SimpleNamespace
        from dynamat.models.constitutive import ZERILLI_ARMSTRONG_FCC
        s = CalibrationState(method_uri=METHOD_PINN)
        s.dataset = SimpleNamespace(model=ZERILLI_ARMSTRONG_FCC)
        assert cw._run_prefix(s) == "ZAPINN"

    def test_unknown_method_falls_back_to_pinn(self):
        s = CalibrationState(method_uri="dyn:UnknownMethod")
        assert cw._run_prefix(s) == "JCPINN"


# ============================================================================
# _resolve_method_label
# ============================================================================

class TestResolveMethodLabel:

    def test_pinn(self):
        s = CalibrationState(method_uri=METHOD_PINN)
        assert cw._resolve_method_label(s) == "PINN"

    def test_simplified(self):
        s = CalibrationState(method_uri=METHOD_SIMPLIFIED_FIT)
        assert cw._resolve_method_label(s) == "SimplifiedFit"

    def test_unknown_logs_warning_and_returns_pinn(self, caplog):
        s = CalibrationState(method_uri="dyn:Mystery")
        with caplog.at_level(logging.WARNING):
            assert cw._resolve_method_label(s) == "PINN"
        assert any("PINN" in r.message for r in caplog.records)


# ============================================================================
# _next_run_sequence
# ============================================================================

class TestNextRunSequence:
    """Counter scans the run_dir for the active prefix/material/scope.

    Signature changed in the folder-restructure commit: the date-part
    component was dropped from the run-folder name; counters are now
    keyed by (prefix, material_slug, ensemble-vs-single).  Each
    scope has its own subdir (single_seed/ vs ensemble/) so the
    caller passes the subdir, not the material root.
    """

    def test_missing_dir_returns_one(self, tmp_path):
        missing = tmp_path / "SS316" / "single_seed"
        assert cw._next_run_sequence(
            missing, "PINN", "SS316", ensemble=False,
        ) == 1

    def test_empty_dir_returns_one(self, tmp_path):
        run_dir = tmp_path / "SS316" / "single_seed"
        run_dir.mkdir(parents=True)
        assert cw._next_run_sequence(
            run_dir, "PINN", "SS316", ensemble=False,
        ) == 1

    def test_increments_past_max(self, tmp_path):
        run_dir = tmp_path / "SS316" / "single_seed"
        run_dir.mkdir(parents=True)
        (run_dir / "PINN_SS316_001").mkdir()
        (run_dir / "PINN_SS316_002").mkdir()
        (run_dir / "PINN_SS316_005").mkdir()
        assert cw._next_run_sequence(
            run_dir, "PINN", "SS316", ensemble=False,
        ) == 6

    def test_ignores_foreign_prefix(self, tmp_path):
        run_dir = tmp_path / "SS316" / "single_seed"
        run_dir.mkdir(parents=True)
        (run_dir / "PINN_SS316_001").mkdir()
        (run_dir / "FIT_SS316_005").mkdir()  # different prefix
        # Only PINN_SS316_001 counts -> next is 2
        assert cw._next_run_sequence(
            run_dir, "PINN", "SS316", ensemble=False,
        ) == 2

    def test_ignores_foreign_material(self, tmp_path):
        # Replaces the old test_ignores_foreign_date — date was dropped
        # from the naming, but materials still need to be filtered so
        # a stray A356 entry doesn't bump the SS316 counter.  In
        # practice each material has its own sub-tree so this branch
        # is defensive, not load-bearing.
        run_dir = tmp_path / "shared" / "single_seed"
        run_dir.mkdir(parents=True)
        (run_dir / "PINN_A356_005").mkdir()  # different material
        assert cw._next_run_sequence(
            run_dir, "PINN", "SS316", ensemble=False,
        ) == 1

    def test_ignores_non_directories(self, tmp_path):
        run_dir = tmp_path / "SS316" / "single_seed"
        run_dir.mkdir(parents=True)
        (run_dir / "PINN_SS316_007.txt").write_text("not a dir")
        assert cw._next_run_sequence(
            run_dir, "PINN", "SS316", ensemble=False,
        ) == 1

    def test_single_and_ensemble_counters_independent(self, tmp_path):
        """An ensemble entry in the same scope must not bump the
        single-seed counter (and vice-versa) — they live in sibling
        subdirs, but the regex defensively filters by scope too."""
        single_dir = tmp_path / "SS316" / "single_seed"
        single_dir.mkdir(parents=True)
        # An entry with _Ensemble_ in its name in the single_seed
        # scope is malformed but defensively shouldn't bump the
        # single-seed counter.
        (single_dir / "PINN_SS316_Ensemble_005").mkdir()
        assert cw._next_run_sequence(
            single_dir, "PINN", "SS316", ensemble=False,
        ) == 1

    def test_ensemble_naming_pattern(self, tmp_path):
        ensemble_dir = tmp_path / "SS316" / "ensemble"
        ensemble_dir.mkdir(parents=True)
        (ensemble_dir / "PINN_SS316_Ensemble_001").mkdir()
        (ensemble_dir / "PINN_SS316_Ensemble_003").mkdir()
        assert cw._next_run_sequence(
            ensemble_dir, "PINN", "SS316", ensemble=True,
        ) == 4


# ============================================================================
# Held run numbers: a number a record still names is never handed out
# ============================================================================

_SIM_TTL = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
    "dyn:SIM_{n} prov:used dyn:{card} .\n"
)


class TestHeldRunNumbers:
    """A record naming a run's card or activity holds the run's number."""

    @pytest.fixture
    def data(self, tmp_path):
        """A scratch data tree: ``calibration/SS316/single_seed`` + siblings."""
        single = tmp_path / "data" / "calibration" / "SS316" / "single_seed"
        single.mkdir(parents=True)
        return tmp_path / "data"

    @staticmethod
    def _record(path: Path, card: str, n: int = 1) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_SIM_TTL.format(n=n, card=card), encoding="utf-8")
        return path

    def test_a_deleted_top_run_named_by_a_simulation_is_not_reused(self, data):
        single = data / "calibration" / "SS316" / "single_seed"
        (single / "JCPINN_SS316_001").mkdir()
        (single / "JCPINN_SS316_002").mkdir()
        self._record(data / "specimens" / "S1" / "S1_SimRun_1" / "sim.ttl",
                     "JCPINN_SS316_003_CalibCard")
        assert cw._next_run_sequence(single, "JCPINN", "SS316", ensemble=False) == 4

    def test_a_fork_naming_the_activity_holds_it(self, data):
        single = data / "calibration" / "SS316" / "single_seed"
        fork = single / "JCPINN_SS316_002"
        fork.mkdir()
        (fork / "JCPINN_SS316_002_calibration_activity.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "dyn:JCPINN_SS316_002_CalibActivity prov:wasInformedBy "
            "<https://dynamat.utep.edu/ontology#JCPINN_SS316_007_CalibActivity> .\n",
            encoding="utf-8",
        )
        assert cw._next_run_sequence(single, "JCPINN", "SS316", ensemble=False) == 8

    def test_the_number_frees_itself_once_no_record_names_it(self, data):
        single = data / "calibration" / "SS316" / "single_seed"
        (single / "JCPINN_SS316_002").mkdir()
        sim = self._record(data / "batches" / "B1" / "sim.ttl", "JCPINN_SS316_005_CalibCard")
        assert cw._next_run_sequence(single, "JCPINN", "SS316", ensemble=False) == 6
        sim.unlink()
        assert cw._next_run_sequence(single, "JCPINN", "SS316", ensemble=False) == 3

    def test_a_literal_mention_holds_too(self, data):
        single = data / "calibration" / "SS316" / "single_seed"
        (data / "individuals").mkdir()
        (data / "individuals" / "notes.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            'dyn:Note dyn:hasNote "started from JCPINN_SS316_004_CalibCard" .\n',
            encoding="utf-8",
        )
        assert cw._next_run_sequence(single, "JCPINN", "SS316", ensemble=False) == 5

    def test_other_counters_are_not_held(self, data):
        single = data / "calibration" / "SS316" / "single_seed"
        for n, card in enumerate(("JCPINN_A356_009_CalibCard", "ZAPINN_SS316_009_CalibCard",
                                  "JCPINN_SS316_Ensemble_009_CalibCard",
                                  "XJCPINN_SS316_009_CalibCard")):
            self._record(data / "specimens" / f"sim{n}.ttl", card, n)
        assert cw._next_run_sequence(single, "JCPINN", "SS316", ensemble=False) == 1
        ensemble = data / "calibration" / "SS316" / "ensemble"
        assert cw._next_run_sequence(ensemble, "JCPINN", "SS316", ensemble=True) == 10

    def test_given_held_numbers_skip_the_scan(self, data, monkeypatch):
        single = data / "calibration" / "SS316" / "single_seed"
        monkeypatch.setattr(cw, "_records_naming_runs",
                            lambda *a, **k: pytest.fail("scanned"))
        assert cw._next_run_sequence(single, "JCPINN", "SS316", ensemble=False,
                                     held={11}) == 12

    def test_resolve_skips_a_held_number(self, data):
        s = CalibrationState(material_name="SS316", method_uri=METHOD_PINN)
        prefix = cw._run_prefix(s)
        self._record(data / "specimens" / "S1" / "sim.ttl", f"{prefix}_SS316_003_CalibCard")
        dest = cw.resolve_calibration_destination(s, base_dir=data / "calibration")
        assert dest.name == f"{prefix}_SS316_004"
        # An explicit number is taken as given; the Export page refuses it.
        dest = cw.resolve_calibration_destination(s, base_dir=data / "calibration", sequence=3)
        assert dest.name == f"{prefix}_SS316_003"

    def test_held_roots_of_a_scratch_tree_stay_in_it(self, data):
        roots = cw._held_roots(data / "calibration" / "SS316" / "single_seed")
        assert set(roots) == {data / name for name in
                              ("calibration", "specimens", "batches", "individuals")}

    def test_a_folder_outside_the_layout_gives_no_roots(self, tmp_path):
        # /tmp/run1's "calibration root" would be the drive root.
        assert cw._held_roots(tmp_path / "loose") == ()
        assert cw.records_holding_runs([Path("/tmp/run1")]) == {}

    def test_held_roots_of_the_configured_tree_are_every_data_root(self, tmp_path, monkeypatch):
        from dynamat.config import config
        from dynamat.sync.reconcile import referrer_roots

        for attr in ("SPECIMENS_DIR", "CALIBRATION_DIR", "BATCHES_DIR", "USER_INDIVIDUALS_DIR",
                     "RESTRICTED_SPECIMENS_DIR", "RESTRICTED_CALIBRATION_DIR",
                     "RESTRICTED_BATCHES_DIR", "RESTRICTED_INDIVIDUALS_DIR"):
            monkeypatch.setattr(config, attr, tmp_path / attr.lower())
        run_dir = tmp_path / "calibration_dir" / "SS316" / "single_seed"
        assert cw._held_roots(run_dir) == referrer_roots()
        assert tmp_path / "restricted_specimens_dir" in cw._held_roots(run_dir)


class TestRecordsHoldingRuns:
    def test_a_runs_own_files_do_not_hold_it(self, tmp_path):
        run = tmp_path / "calibration" / "SS316" / "single_seed" / "JCPINN_SS316_003"
        TestHeldRunNumbers._record(run / "card.ttl", "JCPINN_SS316_003_CalibCard")
        assert cw.records_holding_runs([run]) == {}

    def test_records_outside_the_selection_are_listed(self, tmp_path):
        single = tmp_path / "calibration" / "SS316" / "single_seed"
        doomed = [single / "JCPINN_SS316_003", single / "JCPINN_SS316_004"]
        # 004 is a fork of 003: deleted together, that link does not count.
        TestHeldRunNumbers._record(doomed[1] / "card.ttl", "JCPINN_SS316_003_CalibCard")
        sim = TestHeldRunNumbers._record(tmp_path / "specimens" / "S" / "sim.ttl",
                                         "JCPINN_SS316_004_CalibCard")
        assert cw.records_holding_runs(doomed) == {"JCPINN_SS316_004": [sim]}

    def test_described_with_a_count_past_five(self, tmp_path):
        paths = [tmp_path / f"S{n}" / "sim.ttl" for n in range(7)]
        line, = cw.describe_holding_records({"JCPINN_SS316_004": paths})
        assert line.startswith("JCPINN_SS316_004 — 7 records: S0/sim.ttl, S1/sim.ttl")
        assert line.endswith("S4/sim.ttl and 2 more")
        one, = cw.describe_holding_records({"JCPINN_SS316_004": paths[:1]})
        assert one == "JCPINN_SS316_004 — 1 record: S0/sim.ttl"


# ============================================================================
# resolve_calibration_destination
# ============================================================================

class TestResolveDestination:
    """Layout: ``<base>/<material>/{single_seed,ensemble}/<run>``.

    Single-seed runs land under ``single_seed/`` with name
    ``PINN_<material>_<NNN>``.  Ensemble runs land under
    ``ensemble/`` with name ``PINN_<material>_Ensemble_<NNN>``.
    No date-part in the name anymore.
    """

    def test_builds_single_seed_layout(self, tmp_path):
        s = CalibrationState(
            material_name="SS316",
            method_uri=METHOD_PINN,
        )
        dest = cw.resolve_calibration_destination(s, base_dir=tmp_path)
        # <base>/<material>/single_seed/<prefix>_<material>_<NNN>
        assert dest.parent.name == "single_seed"
        assert dest.parent.parent.name == "SS316"
        assert dest.parent.parent.parent == tmp_path
        assert dest.name == "JCPINN_SS316_001"

    def test_sequence_override_bypasses_scan(self, tmp_path):
        """Explicit sequence (Run # spinner / contested renumber) wins.

        The auto scan would allocate 003 here; the override pins 007
        regardless of what the local directory holds — the escape
        hatch from the two-workstation same-slot race.
        """
        s = CalibrationState(material_name="SS316", method_uri=METHOD_PINN)
        sub = tmp_path / "SS316" / "single_seed"
        (sub / "JCPINN_SS316_001").mkdir(parents=True)
        (sub / "JCPINN_SS316_002").mkdir()
        dest = cw.resolve_calibration_destination(
            s, base_dir=tmp_path, sequence=7,
        )
        assert dest.name == "JCPINN_SS316_007"

    def test_sequence_none_still_auto_allocates(self, tmp_path):
        s = CalibrationState(material_name="SS316", method_uri=METHOD_PINN)
        sub = tmp_path / "SS316" / "single_seed"
        (sub / "JCPINN_SS316_001").mkdir(parents=True)
        (sub / "JCPINN_SS316_002").mkdir()
        dest = cw.resolve_calibration_destination(s, base_dir=tmp_path)
        assert dest.name == "JCPINN_SS316_003"

    def test_builds_ensemble_layout(self, tmp_path):
        s = CalibrationState(
            material_name="SS316",
            method_uri=METHOD_PINN,
            ensemble_enabled=True,
            ensemble_size=5,
        )
        # Faking is_ensemble() — the wizard sets training_result with
        # an EnsembleResult so is_ensemble() returns True; here we
        # just attach an object that has consensus_params so the
        # CalibrationState.is_ensemble() check succeeds.
        s.training_result = SimpleNamespace(consensus_params={"A": 1.0})
        dest = cw.resolve_calibration_destination(s, base_dir=tmp_path)
        assert dest.parent.name == "ensemble"
        assert dest.parent.parent.name == "SS316"
        assert dest.name == "JCPINN_SS316_Ensemble_001"

    def test_does_not_create_destination(self, tmp_path):
        s = CalibrationState(material_name="SS316", method_uri=METHOD_PINN)
        dest = cw.resolve_calibration_destination(s, base_dir=tmp_path)
        assert not dest.exists()

    def test_simplified_fit_uses_fit_prefix(self, tmp_path):
        s = CalibrationState(
            material_name="SS316",
            method_uri=METHOD_SIMPLIFIED_FIT,
        )
        dest = cw.resolve_calibration_destination(s, base_dir=tmp_path)
        assert dest.name.startswith("JCFIT_")

    def test_str_base_dir_coerced_to_path(self, tmp_path):
        s = CalibrationState(material_name="SS316", method_uri=METHOD_PINN)
        dest = cw.resolve_calibration_destination(s, base_dir=str(tmp_path))
        assert isinstance(dest, Path)
        # <base>/<material>/single_seed/<run> — three parents up to base.
        assert dest.parent.parent.parent == tmp_path

    def test_unknown_material_name_lands_under_unknown_dir(self, tmp_path):
        s = CalibrationState(material_name=None, method_uri=METHOD_PINN)
        dest = cw.resolve_calibration_destination(s, base_dir=tmp_path)
        # Two parents up — single_seed/ is the immediate parent, then
        # the material slug ("unknown" for None input).
        assert dest.parent.parent.name == "unknown"


# ============================================================================
# _resolve_seed
# ============================================================================

class TestResolveSeed:

    def test_no_training_config_returns_zero(self):
        assert cw._resolve_seed(CalibrationState()) == 0

    def test_config_with_seed_returns_int(self):
        s = CalibrationState(training_config=SimpleNamespace(seed=42))
        assert cw._resolve_seed(s) == 42

    def test_config_with_str_seed_coerced(self):
        s = CalibrationState(training_config=SimpleNamespace(seed="7"))
        assert cw._resolve_seed(s) == 7

    def test_config_without_seed_attr_returns_zero(self):
        s = CalibrationState(training_config=SimpleNamespace(other="x"))
        assert cw._resolve_seed(s) == 0

    def test_unparsable_seed_returns_zero(self):
        s = CalibrationState(training_config=SimpleNamespace(seed="not_a_number"))
        assert cw._resolve_seed(s) == 0


# ============================================================================
# _build_analysis_files
# ============================================================================

class TestBuildAnalysisFiles:
    """One AnalysisFile entry per concrete on-disk file.

    Post-refactor: folder pointers and the activity-self-reference
    are gone.  Entries break down as:

    - Top-level deliverables: parameter card TTL, training card
      JSON, every ``*.pt`` checkpoint scanned from ``output_dir``.
      Activity TTL itself is NOT listed (self-reference dropped).
    - Sub-folder contents: every actual file inside ``logs/``,
      ``assessment/``, ``surfaces/`` (one level deep).
    - MAT_224 CSVs are NOT listed here — the parameter card owns
      them via ``dyn:hasMAT224Table`` typed predicate.
    """

    def test_minimum_entries_when_temp_empty(self, tmp_path):
        # Empty temp: only the two static top-level deliverables
        # (parameter card TTL + training card JSON).  No checkpoints
        # to scan, no sub-folder files, no MAT_224 entries.
        result = cw._build_analysis_files("Activity_X", tmp_path)
        paths = [d["path"] for d in result]
        assert "parameter_card.ttl" in paths
        assert "training_card.json" in paths
        # Self-reference dropped.
        assert "calibration_activity.ttl" not in paths

    def test_no_folder_pointers(self, tmp_path):
        # Folders aren't listed as standalone entries — only their
        # individual file contents are.
        result = cw._build_analysis_files("Activity_X", tmp_path)
        paths = [d["path"] for d in result]
        assert not any(p.endswith("/") for p in paths)

    def test_checkpoint_pt_files_scanned_from_output_dir(self, tmp_path):
        (tmp_path / "checkpoint_final.pt").write_bytes(b"\x00")
        (tmp_path / "checkpoint_best_data.pt").write_bytes(b"\x00")
        result = cw._build_analysis_files(
            "Activity_X", tmp_path, run_name="PINN_SS316_001",
        )
        paths = {d["path"] for d in result}
        assert "PINN_SS316_001_checkpoint_final.pt" in paths
        assert "PINN_SS316_001_checkpoint_best_data.pt" in paths

    def test_subfolder_files_enumerated(self, tmp_path):
        (tmp_path / "logs").mkdir()
        (tmp_path / "logs" / "epoch_metrics.csv").write_text("epoch,loss\n0,1.0\n")
        (tmp_path / "assessment").mkdir()
        (tmp_path / "assessment" / "per_test_metrics.csv").write_text("id\n")
        (tmp_path / "surfaces").mkdir()
        (tmp_path / "surfaces" / "sigma_vs_eps.csv").write_text("e,s\n")

        result = cw._build_analysis_files("Activity_X", tmp_path)
        paths = {d["path"] for d in result}
        assert "logs/epoch_metrics.csv" in paths
        assert "assessment/per_test_metrics.csv" in paths
        assert "surfaces/sigma_vs_eps.csv" in paths

    def test_mat224_never_listed_on_activity(self, tmp_path):
        """MAT_224 files are owned by the parameter card via the typed
        ``dyn:hasMAT224Table`` predicate.  The activity's
        ``dyn:hasAnalysisFile`` list intentionally excludes them so
        the URI inventory has one family per file, not two.
        """
        result = cw._build_analysis_files("Activity_X", tmp_path)
        paths = [d["path"] for d in result]
        assert not any(p.startswith("mat224/") for p in paths)
        assert not any(uri.startswith("Activity_X_MAT224")
                       for uri in (d["uri"] for d in result))

    def test_run_name_prefixes_top_level_files_only(self, tmp_path):
        (tmp_path / "checkpoint_final.pt").write_bytes(b"\x00")
        (tmp_path / "logs").mkdir()
        (tmp_path / "logs" / "epoch_metrics.csv").write_text("x\n")
        result = cw._build_analysis_files(
            "Activity_X", tmp_path, run_name="PINN_SS316_001",
        )
        paths = {d["path"] for d in result}
        # Top-level files get the prefix.
        assert "PINN_SS316_001_parameter_card.ttl" in paths
        assert "PINN_SS316_001_training_card.json" in paths
        assert "PINN_SS316_001_checkpoint_final.pt" in paths
        # Sub-folder file contents stay un-prefixed — folder names
        # are stable across all runs in the material's tree.
        assert "logs/epoch_metrics.csv" in paths

    def test_prefixed_checkpoints_are_not_double_prefixed(self, tmp_path):
        """In-place re-export scans a loaded run folder whose .pt files
        already carry the run prefix; prefixing again pointed the
        AnalysisFile at a nonexistent path and minted URIs that
        differed from the original export's."""
        run = "PINN_SS316_001"
        (tmp_path / f"{run}_checkpoint_final.pt").write_bytes(b"\x00")
        result = cw._build_analysis_files(
            "Activity_X", tmp_path, run_name=run,
        )
        by_path = {d["path"]: d for d in result}
        assert f"{run}_checkpoint_final.pt" in by_path
        assert f"{run}_{run}_checkpoint_final.pt" not in by_path
        # URI + label use the bare stem, matching a fresh export's.
        entry = by_path[f"{run}_checkpoint_final.pt"]
        assert entry["uri"] == "Activity_X_checkpoint_final"
        assert entry["label"] == "Checkpoint: checkpoint_final"

    def test_paths_are_relative(self, tmp_path):
        (tmp_path / "checkpoint_final.pt").write_bytes(b"\x00")
        (tmp_path / "logs").mkdir()
        (tmp_path / "logs" / "metrics.csv").write_text("x\n")
        result = cw._build_analysis_files("Activity_X", tmp_path)
        for d in result:
            assert not Path(d["path"]).is_absolute(), (
                f"AnalysisFile path leaked absolute: {d['path']}"
            )

    def test_activity_id_propagates_to_uris(self, tmp_path):
        (tmp_path / "checkpoint_final.pt").write_bytes(b"\x00")
        result = cw._build_analysis_files("Act123", tmp_path)
        uris = [d["uri"] for d in result]
        assert all(uri.startswith("Act123_") for uri in uris)

    def test_dict_keys_are_uri_label_path_only(self, tmp_path):
        (tmp_path / "checkpoint_final.pt").write_bytes(b"\x00")
        result = cw._build_analysis_files("Act", tmp_path)
        for d in result:
            assert set(d.keys()) == {"uri", "label", "path"}

    def test_no_activity_self_reference(self, tmp_path):
        """Regression: activity TTL is no longer listed as an AnalysisFile."""
        result = cw._build_analysis_files(
            "Activity_X", tmp_path, run_name="PINN_SS316_001",
        )
        paths = [d["path"] for d in result]
        labels = [d["label"] for d in result]
        assert "PINN_SS316_001_calibration_activity.ttl" not in paths
        assert "calibration_activity.ttl" not in paths
        assert not any("activity" in label.lower() and "calibration" in label.lower()
                       for label in labels)


class TestWriteSingleSeedJsonName:
    """The staged JSON must carry the run prefix like its TTL siblings.

    The bare "training_card.json" the ensemble/fit writers use relies
    on _prefix_top_level_files renaming at finalize — but the in-place
    re-export path (loaded-run snapshot rebuild) skips finalize's
    rename, so a bare write left the loaded run's stale prefixed JSON
    beside a fresh bare one; the pre-flight's prefixed-first
    resolution then read the OLD head and blocked the export it had
    just rebuilt (run 060 retrofit, 2026-08-05).
    """

    def test_json_written_under_the_run_prefix(self, tmp_path, monkeypatch):
        from types import SimpleNamespace
        from dynamat.models.calibration.io import json_writer as jw_mod
        from dynamat.models.calibration.io import ttl_writer as tw_mod

        written = {}

        class _FakeJsonWriter:
            def write(self, data, path):
                written["json_path"] = Path(path)
                written["jc_params"] = data.get("jc_params")

        class _FakeTTLWriter:
            def __init__(self, om):
                pass
            def write_activity(self, data, path):
                written["activity_path"] = Path(path)
            def write_parameter_card(self, data, path):
                written["card_path"] = Path(path)

        monkeypatch.setattr(jw_mod, "TrainingCardWriter", _FakeJsonWriter)
        monkeypatch.setattr(tw_mod, "CalibrationTTLWriter", _FakeTTLWriter)

        state = CalibrationState()
        state.output_dir = tmp_path
        state.method_uri = f"{cw.DYN_NAMESPACE_URI}Method_PINN"
        state.training_result = SimpleNamespace(
            jc_params={"A": 599.1, "B": 1478.6, "n": 0.72, "C": 0.0355,
                       "m": 1.0},
        )
        cw._write_single_seed_artefacts(
            state, ontology_manager=None, run_name="JCPINN_SS316_060",
            created_by=_CREATOR,
        )
        assert written["json_path"].name == "JCPINN_SS316_060_training_card.json"
        assert written["jc_params"]["C"] == 0.0355
        # TTL siblings keep the same prefix scheme.
        assert written["activity_path"].name == (
            "JCPINN_SS316_060_calibration_activity.ttl"
        )
        assert written["card_path"].name == "JCPINN_SS316_060_parameter_card.ttl"


# ============================================================================
# _build_optimizer_block
# ============================================================================

class TestBuildOptimizerBlock:

    def test_none_config_minimal_block(self):
        s = CalibrationState(method_uri=METHOD_PINN)
        result = cw._build_optimizer_block(s, "PINN")
        assert result == {"type": "PINN"}

    def test_simplified_fit_block(self):
        cfg = SimpleNamespace(
            method="trf", ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=1000,
        )
        s = CalibrationState(training_config=cfg)
        result = cw._build_optimizer_block(s, "SimplifiedFit")
        assert result["type"] == "scipy.optimize.least_squares"
        assert result["method"] == "trf"
        assert result["ftol"] == pytest.approx(1e-8)
        assert result["max_nfev"] == 1000

    def test_pinn_block(self):
        cfg = SimpleNamespace(
            max_epochs=5000,
            phase1_epochs=1000,
            phase2_start=1000,
            phase3_start=4000,
            lr_initial=1e-3,
            lr_final=1e-5,
            constitutive_optimizer="adam",
            constitutive_lr=1e-3,
        )
        s = CalibrationState(
            training_config=cfg,
            ensemble_enabled=True,
            ensemble_size=5,
        )
        result = cw._build_optimizer_block(s, "PINN")
        assert result["type"] == "PINNTrainer"
        assert result["max_epochs"] == 5000
        assert result["ensemble_enabled"] is True
        assert result["ensemble_size"] == 5

    def test_pinn_no_ensemble_size_when_disabled(self):
        cfg = SimpleNamespace(max_epochs=5000)
        s = CalibrationState(
            training_config=cfg,
            ensemble_enabled=False,
            ensemble_size=5,
        )
        result = cw._build_optimizer_block(s, "PINN")
        assert result["ensemble_size"] is None


# ============================================================================
# _build_activity_data
# ============================================================================

class TestBuildActivityData:

    def _state(self) -> CalibrationState:
        return CalibrationState(
            material_uri=DYN_NS + "SS316",
            material_name="SS316",
            method_uri=METHOD_PINN,
            training_config=SimpleNamespace(seed=42),
            calibration_config_form_data={"k": "v"},
            dataset=SimpleNamespace(
                jc_bounds=SimpleNamespace(source_uri="dyn:Level2Bounds"),
                tests=[
                    SimpleNamespace(test_uri="dyn:Test1"),
                    SimpleNamespace(test_uri="dyn:Test2"),
                    SimpleNamespace(test_uri=""),  # empty — should be skipped
                ],
            ),
        )

    def test_returns_dict_with_documented_keys(self, tmp_path):
        data = cw._build_activity_data(
            created_by=_CREATOR,
            state=self._state(),
            activity_id="Act_X",
            card_id="Card_X",
            method_label="PINN",
            timestamp="2026-05-18T10:00:00",
            output_dir=tmp_path,
        )
        assert data["activity_id"] == "Act_X"
        assert data["method"] == "PINN"
        assert data["seed"] == 42
        assert data["material_uri"] == DYN_NS + "SS316"
        assert data["card_uri"] == "dyn:Card_X"
        assert data["timestamp"] == "2026-05-18T10:00:00"

    def test_empty_test_uris_skipped(self, tmp_path):
        data = cw._build_activity_data(
            created_by=_CREATOR,
            state=self._state(),
            activity_id="A", card_id="C",
            method_label="PINN", timestamp="ts", output_dir=tmp_path,
        )
        assert data["test_uris"] == ["dyn:Test1", "dyn:Test2"]

    def test_bounds_uri_extracted(self, tmp_path):
        data = cw._build_activity_data(
            created_by=_CREATOR,
            state=self._state(),
            activity_id="A", card_id="C",
            method_label="PINN", timestamp="ts", output_dir=tmp_path,
        )
        assert data["bounds_uri"] == "dyn:Level2Bounds"
        # A corridor without a checksum (a stand-in, or a card read before
        # they were recorded) records the link alone.
        assert data["bounds_digests"] == {}

    def test_bounds_checksum_as_read(self, tmp_path):
        state = self._state()
        state.dataset.jc_bounds.value_digest = "c3" * 32
        data = cw._build_activity_data(
            created_by=_CREATOR, state=state, activity_id="A", card_id="C",
            method_label="PINN", timestamp="ts", output_dir=tmp_path,
        )
        assert data["bounds_digests"] == {"dyn:Level2Bounds": "c3" * 32}

    def test_no_dataset_zero_bounds_and_tests(self, tmp_path):
        s = CalibrationState(
            material_uri=DYN_NS + "SS316",
            method_uri=METHOD_PINN,
        )
        data = cw._build_activity_data(
            created_by=_CREATOR,
            state=s,
            activity_id="A", card_id="C",
            method_label="PINN", timestamp="ts", output_dir=tmp_path,
        )
        assert data["test_uris"] == []
        assert data["bounds_uri"] == ""
        assert data["bounds_digests"] == {}


# ============================================================================
# _build_json_data
# ============================================================================

class TestBuildJsonDataTestsBlock:

    def test_strain_rate_mean_reduced_over_the_assessment_window(self):
        """Regression: the card averaged strain rate over the whole record.

        A real SHPB record is ~25k points of which only the loading
        window carries flow; the rest is pre-trigger baseline, elastic
        ramp and ring-down at ~0 /s.  Averaging unmasked understated
        every SS316 test by 1.7-2.7x versus ``per_test_metrics.csv``,
        which reduces over ``TestData.assessment_mask``.  The card must
        now agree with the assessment CSV exactly.

        ``n_points`` deliberately stays the full record length — it
        describes the stored series, not the assessment window.
        """
        import numpy as np

        n = 100
        rate = np.zeros(n)
        rate[40:60] = 2000.0
        mask = np.zeros(n, dtype=bool)
        mask[40:60] = True
        state = CalibrationState(
            material_uri=DYN_NS + "SS316",
            method_uri=METHOD_PINN,
            training_config=SimpleNamespace(seed=1),
            dataset=SimpleNamespace(
                jc_bounds=SimpleNamespace(source_uri="dyn:B", names=lambda: []),
                tests=[SimpleNamespace(
                    test_uri="dyn:T1", test_id="T1", specimen_id="S1",
                    stress=np.zeros(n), strain_rate=rate,
                    w_point=mask.astype(float), assessment_mask=mask,
                )],
            ),
        )
        data = cw._build_json_data(
            state=state, method_label="PINN", timestamp="ts",
        )
        entry = data["tests"][0]
        assert entry["n_points"] == n
        assert entry["strain_rate_mean"] == pytest.approx(2000.0)
        # The old unmasked mean would have been 400.0 (diluted 5x).
        assert entry["strain_rate_mean"] != pytest.approx(400.0)


# ============================================================================
# _build_card_data
# ============================================================================

class TestBuildCardData:

    @pytest.mark.parametrize("mode, parent", [
        ("fork", {"parent_card_uri": "dyn:P_Card", "parent_card_digest": "d4" * 32}),
        ("continue", {"parent_card_uri": "dyn:P_Card", "parent_card_digest": "d4" * 32}),
        ("new", {}),
    ])
    def test_parent_card_and_its_checksum(self, mode, parent):
        s = CalibrationState(
            material_uri=DYN_NS + "SS316", method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            workflow_mode=mode, parent_card_uri="dyn:P_Card", parent_card_digest="d4" * 32,
        )
        data = cw._build_card_data(
            created_by=_CREATOR, state=s, activity_id="Act_X", card_id="Card_X",
        )
        assert {k: data[k] for k in ("parent_card_uri", "parent_card_digest") if k in data} == parent

    def test_documented_keys_present(self):
        s = CalibrationState(
            material_uri=DYN_NS + "SS316",
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            uncertainty={
                "standard_errors": {"A": 5.0},
                "identifiability_flag_m": "weak",
            },
            assessment={"summary": {"RMSE_median": 12.5}},
        )
        data = cw._build_card_data(
            created_by=_CREATOR,
            state=s, activity_id="Act_X", card_id="Card_X", is_active=True,
        )
        assert data["card_id"] == "Card_X"
        assert data["material_uri"] == DYN_NS + "SS316"
        assert data["activity_uri"] == "dyn:Act_X"
        assert data["is_active"] is True
        assert data["jc_params"] == {"A": 350.0}
        assert data["standard_errors"] == {"A": 5.0}
        assert data["identifiability_flag_m"] == "weak"

    def test_is_active_defaults_to_false(self):
        s = CalibrationState(
            material_uri=DYN_NS + "SS316",
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
        )
        data = cw._build_card_data(
            created_by=_CREATOR,
            state=s, activity_id="Act_X", card_id="Card_X",
        )
        # New default — user must opt in via the Export-page
        # "Mark as active" checkbox.  A freshly-trained card is not
        # authoritative until the user has reviewed diagnostics.
        assert data["is_active"] is False

    def test_dqv_metrics_derived_from_summary(self):
        # Assessment has no pre-shaped dqv_metrics — derived from summary
        s = CalibrationState(
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            assessment={"summary": {"RMSE_median": 12.5}},
        )
        data = cw._build_card_data(
            created_by=_CREATOR,
            state=s, activity_id="A", card_id="C",
        )
        assert len(data["dqv_metrics"]) == 1
        assert data["dqv_metrics"][0]["metric_uri"] == "dyn:RMSEMetric"

    def test_edot_ref_from_dataset(self):
        # Dynamic-convention dataset (e.g. SS316 bounds card) — the
        # card payload carries it for dyn:hasReferenceStrainRate.
        s = CalibrationState(
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            dataset=SimpleNamespace(edot_ref=2000.0),
        )
        data = cw._build_card_data(created_by=_CREATOR, state=s, activity_id="A", card_id="C")
        assert data["edot_ref"] == 2000.0

    def test_edot_ref_defaults_to_one_without_dataset(self):
        s = CalibrationState(
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
        )
        data = cw._build_card_data(created_by=_CREATOR, state=s, activity_id="A", card_id="C")
        assert data["edot_ref"] == 1.0

    def test_surface_profile_uri_derived_from_the_stamped_strings(self):
        # From the assessment-time stamps, NOT the current in-code
        # profile: re-exporting a run judged under a superseded profile
        # must link the individual that actually produced its verdict.
        s = CalibrationState(
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            assessment={"summary": {
                "surface_profile": "ZA",
                "surface_profile_version": "2026-08-14",
            }},
        )
        data = cw._build_card_data(created_by=_CREATOR, state=s, activity_id="A", card_id="C")
        assert data["surface_profile_uri"] == "dyn:ZASurfaceProfile_2026_08_14"

    def test_surface_profile_uri_empty_without_stamps(self):
        # Fit runs and gate-unknown runs stamp nothing — the card must
        # not claim a profile.
        s = CalibrationState(
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            assessment={"summary": {"RMSE_median": 12.5}},
        )
        data = cw._build_card_data(created_by=_CREATOR, state=s, activity_id="A", card_id="C")
        assert data["surface_profile_uri"] == ""


# ============================================================================
# _build_mat224_tables
# ============================================================================

class TestBuildMat224Tables:

    def test_empty_predictions_returns_empty(self):
        s = CalibrationState(forward_predictions=None)
        assert cw._build_mat224_tables(s, "CardX") == []

    def test_empty_dict_returns_empty(self):
        s = CalibrationState(forward_predictions={})
        assert cw._build_mat224_tables(s, "CardX") == []

    def test_one_entry_per_rate_plus_table1(self):
        s = CalibrationState(forward_predictions={1000: "p1", 5000: "p2"})
        entries = cw._build_mat224_tables(s, "Card_A356_001")
        # 2 per-rate + 1 consolidated.
        assert len(entries) == 3
        paths = [e["path"] for e in entries]
        assert "mat224/load_curve_1000s.csv" in paths
        assert "mat224/load_curve_5000s.csv" in paths
        assert "mat224/mat224_table1.csv" in paths

    def test_uris_prefixed_with_card_id(self):
        s = CalibrationState(forward_predictions={1000: "p1"})
        entries = cw._build_mat224_tables(s, "Card_X")
        uris = [e["uri"] for e in entries]
        assert "Card_X_MAT224_1000s" in uris
        assert "Card_X_MAT224_Table1" in uris

    def test_rates_sorted_ascending(self):
        s = CalibrationState(forward_predictions={5000: "p2", 1000: "p1", 3000: "p3"})
        entries = cw._build_mat224_tables(s, "Card_X")
        # Per-rate entries first (sorted), then consolidated table.
        rate_paths = [e["path"] for e in entries[:-1]]
        assert rate_paths == [
            "mat224/load_curve_1000s.csv",
            "mat224/load_curve_3000s.csv",
            "mat224/load_curve_5000s.csv",
        ]

    def test_za_model_emits_no_mat224_instance(self):
        # Zerilli-Armstrong has no native LS-DYNA tabulated card
        # (tabulated_card is None), so no dyn:MAT224Table links are built —
        # its forward curves ship as a generic surrogate, not a MAT_224
        # instance.  JC (tabulated_card == "MAT_224") still builds entries.
        from types import SimpleNamespace

        from dynamat.models.constitutive import get_model

        s = CalibrationState(forward_predictions={1000: "p1", 5000: "p2"})
        s.dataset = SimpleNamespace(model=get_model("zerilli_armstrong_fcc"))
        assert cw._build_mat224_tables(s, "Card_X") == []
        # Same predictions under the JC default → entries are built.
        s_jc = CalibrationState(forward_predictions={1000: "p1", 5000: "p2"})
        assert len(cw._build_mat224_tables(s_jc, "Card_X")) == 3

    def test_card_data_includes_mat224_tables_when_predictions_present(self):
        s = CalibrationState(
            material_uri=DYN_NS + "A356",
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            forward_predictions={1000: "p1"},
        )
        data = cw._build_card_data(created_by=_CREATOR, state=s, activity_id="Act", card_id="Card")
        assert "mat224_tables" in data
        assert len(data["mat224_tables"]) == 2

    def test_card_data_mat224_tables_empty_without_predictions(self):
        s = CalibrationState(
            material_uri=DYN_NS + "A356",
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
        )
        data = cw._build_card_data(created_by=_CREATOR, state=s, activity_id="Act", card_id="Card")
        assert data["mat224_tables"] == []


# ============================================================================
# _copy_tree
# ============================================================================

class TestCopyTree:

    def test_copies_files_recursively(self, tmp_path):
        src = tmp_path / "src"
        (src / "sub").mkdir(parents=True)
        (src / "a.txt").write_text("hello")
        (src / "sub" / "b.txt").write_text("world")
        dest = tmp_path / "dest"
        cw._copy_tree(src, dest)
        assert (dest / "a.txt").read_text() == "hello"
        assert (dest / "sub" / "b.txt").read_text() == "world"

    def test_overwrites_when_destination_exists(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.txt").write_text("new content")
        dest = tmp_path / "dest"
        dest.mkdir()
        (dest / "a.txt").write_text("old content")
        cw._copy_tree(src, dest)
        assert (dest / "a.txt").read_text() == "new content"


# ============================================================================
# export_calibration_session — failure paths
# ============================================================================

# ============================================================================
# _rewrite_uris_in_ttl — placeholder rewrite
# ============================================================================

class TestRewriteUrisInTtl:

    @staticmethod
    def _write_placeholder_ttl(path: Path) -> None:
        """Write a TTL with placeholder URIs the runner produces."""
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "\n"
            "dyn:_seed_1_CalibActivity rdf:type dyn:JCCalibrationActivity ;\n"
            "    prov:generated dyn:_seed_1_CalibCard .\n"
            "\n"
            "dyn:_seed_1_CalibCard rdf:type dyn:JCParameterCard ;\n"
            "    prov:wasGeneratedBy dyn:_seed_1_CalibActivity .\n",
            encoding="utf-8",
        )

    def test_rewrites_seed_placeholder_uris(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        self._write_placeholder_ttl(ttl)
        cw._rewrite_uris_in_ttl(
            ttl, {"_seed_1_": "PINN_A356_001_"},
        )
        text = ttl.read_text(encoding="utf-8")
        assert "_seed_1_" not in text
        assert "PINN_A356_001_CalibActivity" in text
        assert "PINN_A356_001_CalibCard" in text

    def test_preserves_non_dynamat_uris(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        self._write_placeholder_ttl(ttl)
        cw._rewrite_uris_in_ttl(
            ttl, {"_seed_1_": "PINN_A356_001_"},
        )
        text = ttl.read_text(encoding="utf-8")
        # PROV-O URIs preserved.
        assert "prov:" in text or "http://www.w3.org/ns/prov#" in text

    def test_multiple_placeholders_in_one_pass(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        ttl.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "\n"
            "dyn:_ensemble_CalibCard rdf:type dyn:EnsembleParameterCard ;\n"
            "    prov:hadMember dyn:_seed_1_CalibCard , dyn:_seed_2_CalibCard .\n",
            encoding="utf-8",
        )
        cw._rewrite_uris_in_ttl(ttl, {
            "_ensemble_": "PINN_A356_Ensemble_001_",
            "_seed_1_":   "PINN_A356_001_",
            "_seed_2_":   "PINN_A356_002_",
        })
        text = ttl.read_text(encoding="utf-8")
        assert "_seed_" not in text
        assert "_ensemble_" not in text
        assert "PINN_A356_Ensemble_001_CalibCard" in text
        assert "PINN_A356_001_CalibCard" in text
        assert "PINN_A356_002_CalibCard" in text

    def test_no_match_leaves_file_unchanged_semantically(self, tmp_path):
        ttl = tmp_path / "test.ttl"
        self._write_placeholder_ttl(ttl)
        cw._rewrite_uris_in_ttl(ttl, {"_other_": "Something_"})
        text = ttl.read_text(encoding="utf-8")
        # Placeholders unchanged.
        assert "_seed_1_CalibActivity" in text


# ============================================================================
# log_wall_time — perf instrumentation
# ============================================================================

class TestLogWallTime:

    def test_emits_debug_line_with_label(self, caplog):
        with caplog.at_level(
            logging.DEBUG,
            logger="dynamat.gui.widgets.analysis.strength_model_calibration."
                   "state.calibration_writer",
        ):
            with cw.log_wall_time("test_label"):
                pass
        msgs = [rec.message for rec in caplog.records if "test_label" in rec.message]
        assert msgs, "no debug message emitted"
        assert "took" in msgs[-1]
        assert "s" in msgs[-1]  # ends in seconds

    def test_emits_debug_on_exception(self, caplog):
        with caplog.at_level(
            logging.DEBUG,
            logger="dynamat.gui.widgets.analysis.strength_model_calibration."
                   "state.calibration_writer",
        ):
            with pytest.raises(RuntimeError):
                with cw.log_wall_time("failing_label"):
                    raise RuntimeError("boom")
        msgs = [rec.message for rec in caplog.records if "failing_label" in rec.message]
        # Single timing line emitted even on failure (the finally branch).
        assert msgs

    def test_silent_at_info_level(self, caplog):
        with caplog.at_level(
            logging.INFO,
            logger="dynamat.gui.widgets.analysis.strength_model_calibration."
                   "state.calibration_writer",
        ):
            with cw.log_wall_time("info_silent"):
                pass
        # No DEBUG records when the logger level is INFO.
        msgs = [rec.message for rec in caplog.records if "info_silent" in rec.message]
        assert msgs == []


# ============================================================================
# _inject_mat224_tables_into_card — post-finalize MAT_224 injection
# ============================================================================

class TestInjectMat224TablesIntoCard:

    @staticmethod
    def _write_card_ttl(path: Path, card_local: str = "Card_X") -> None:
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "\n"
            f"dyn:{card_local} rdf:type dyn:JCParameterCard .\n",
            encoding="utf-8",
        )

    def test_empty_list_no_op(self, tmp_path):
        ttl = tmp_path / "card.ttl"
        self._write_card_ttl(ttl)
        original = ttl.read_text(encoding="utf-8")
        cw._inject_mat224_tables_into_card(ttl, "Card_X", [])
        # File untouched (early-return).
        assert ttl.read_text(encoding="utf-8") == original

    def test_adds_typed_links_to_card(self, tmp_path):
        ttl = tmp_path / "card.ttl"
        self._write_card_ttl(ttl, "Card_X")
        entries = [
            {
                "uri": "Card_X_MAT224_1000s",
                "label": "MAT_224 at 1000/s",
                "path": "mat224/load_curve_1000s.csv",
            },
            {
                "uri": "Card_X_MAT224_Table1",
                "label": "MAT_224 consolidated",
                "path": "mat224/mat224_table1.csv",
            },
        ]
        cw._inject_mat224_tables_into_card(ttl, "Card_X", entries)
        text = ttl.read_text(encoding="utf-8")
        assert "hasMAT224Table" in text
        assert "Card_X_MAT224_1000s" in text
        assert "Card_X_MAT224_Table1" in text
        assert "MAT224Table" in text
        assert "csv" in text  # format auto-derived from .csv

    def test_idempotent_on_rerun(self, tmp_path):
        ttl = tmp_path / "card.ttl"
        self._write_card_ttl(ttl, "Card_X")
        entries = [
            {
                "uri": "Card_X_MAT224_1000s",
                "label": "MAT_224 at 1000/s",
                "path": "mat224/load_curve_1000s.csv",
            },
        ]
        cw._inject_mat224_tables_into_card(ttl, "Card_X", entries)
        first = ttl.read_text(encoding="utf-8")
        # Run again — should not duplicate triples (rdflib's
        # set-insertion guarantees this at the graph level).
        cw._inject_mat224_tables_into_card(ttl, "Card_X", entries)
        second = ttl.read_text(encoding="utf-8")
        # Same triple count both times; graph-level identical.
        assert first.count("hasMAT224Table") == second.count("hasMAT224Table")


# ============================================================================
# _set_is_active_in_ttl — toggle dyn:isActive on parameter cards
# ============================================================================

class TestSetIsActiveInTtl:

    @staticmethod
    def _write_card_ttl(path: Path, *, is_active: bool) -> None:
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            "\n"
            "dyn:Card_X rdf:type dyn:JCParameterCard ;\n"
            f"    dyn:isActive \"{str(is_active).lower()}\"^^xsd:boolean .\n",
            encoding="utf-8",
        )

    def test_flips_true_to_false(self, tmp_path):
        ttl = tmp_path / "card.ttl"
        self._write_card_ttl(ttl, is_active=True)
        changed = cw._set_is_active_in_ttl(ttl, False)
        assert changed is True
        text = ttl.read_text(encoding="utf-8")
        assert "true" not in text.lower().split("isactive ")[-1].split("\n")[0]

    def test_flips_false_to_true(self, tmp_path):
        ttl = tmp_path / "card.ttl"
        self._write_card_ttl(ttl, is_active=False)
        changed = cw._set_is_active_in_ttl(ttl, True)
        assert changed is True

    def test_only_if_currently_true_skips_already_false(self, tmp_path):
        ttl = tmp_path / "card.ttl"
        self._write_card_ttl(ttl, is_active=False)
        original = ttl.read_text(encoding="utf-8")
        changed = cw._set_is_active_in_ttl(
            ttl, False, only_if_currently_true=True,
        )
        assert changed is False
        # File untouched (no re-serialise).
        assert ttl.read_text(encoding="utf-8") == original

    def test_no_is_active_triple_returns_false(self, tmp_path):
        ttl = tmp_path / "card.ttl"
        ttl.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "\n"
            "dyn:Card_Y rdf:type dyn:JCParameterCard .\n",
            encoding="utf-8",
        )
        assert cw._set_is_active_in_ttl(ttl, False) is False


# ============================================================================
# _deactivate_other_cards — global-singleton sweep
# ============================================================================

class TestDeactivateOtherCards:

    @staticmethod
    def _write_active_card(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            "\n"
            "dyn:Card_X rdf:type dyn:JCParameterCard ;\n"
            "    dyn:isActive \"true\"^^xsd:boolean .\n",
            encoding="utf-8",
        )

    @staticmethod
    def _is_active_in_ttl(path: Path) -> bool:
        text = path.read_text(encoding="utf-8").lower()
        # Find the line with isactive; check for true literal.
        for line in text.splitlines():
            if "isactive" in line:
                return "true" in line
        return False

    def test_demotes_prior_cards_in_other_slots(self, tmp_path):
        # Layout: <material>/{single_seed,ensemble}/...
        mat_root = tmp_path / "A356"
        old_single = mat_root / "single_seed" / "PINN_A356_001"
        old_ensemble = mat_root / "ensemble" / "PINN_A356_Ensemble_001"
        new_destination = mat_root / "single_seed" / "PINN_A356_002"
        for slot in (old_single, old_ensemble, new_destination):
            slot.mkdir(parents=True)
            self._write_active_card(slot / "card.ttl")

        state = CalibrationState(material_name="A356")
        cw._deactivate_other_cards(state, new_destination)

        # New destination's card stays active.
        assert self._is_active_in_ttl(new_destination / "card.ttl") is True
        # Prior cards demoted.
        assert self._is_active_in_ttl(old_single / "card.ttl") is False
        assert self._is_active_in_ttl(old_ensemble / "card.ttl") is False

    def test_no_op_when_no_other_active_cards(self, tmp_path):
        mat_root = tmp_path / "A356"
        new_destination = mat_root / "single_seed" / "PINN_A356_001"
        new_destination.mkdir(parents=True)
        self._write_active_card(new_destination / "card.ttl")

        state = CalibrationState(material_name="A356")
        cw._deactivate_other_cards(state, new_destination)
        assert self._is_active_in_ttl(new_destination / "card.ttl") is True

    def test_no_material_name_short_circuits(self, tmp_path):
        # Defensive: missing material name should NOT walk arbitrary trees.
        new_destination = tmp_path / "single_seed" / "PINN_A356_001"
        new_destination.mkdir(parents=True)
        self._write_active_card(new_destination / "card.ttl")

        state = CalibrationState()  # material_name = None
        cw._deactivate_other_cards(state, new_destination)
        # No-op: the new card's flag stays as written.
        assert self._is_active_in_ttl(new_destination / "card.ttl") is True

    def test_unexpected_layout_skips_scan(self, tmp_path, caplog):
        # destination.parent.parent.name != material_slug → skip.
        weird_destination = tmp_path / "unrelated_tree" / "subdir" / "PINN_X_001"
        weird_destination.mkdir(parents=True)
        self._write_active_card(weird_destination / "card.ttl")

        # A potential foreign tree under the unexpected layout that we
        # should NOT touch.
        foreign = tmp_path / "unrelated_tree" / "subdir" / "other_card.ttl"
        self._write_active_card(foreign)

        state = CalibrationState(material_name="A356")  # mismatch with "subdir"
        with caplog.at_level(logging.DEBUG, logger="dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer"):
            cw._deactivate_other_cards(state, weird_destination)
        # No demotions because the layout didn't match.
        assert self._is_active_in_ttl(foreign) is True


# ============================================================================
# set_run_active — post-run promote / clear from the Model Browser
# ============================================================================

class TestSetRunActive:
    """Post-export ``dyn:isActive`` moves, pinned against the singleton.

    The Model Browser's Set/Clear Active action is the only way to
    change the flag after a run is exported, and the FEA deck builder
    selects a material's card purely on that flag — so both the
    promotion sweep and the "clear leaves the material with no active
    card" state are contract, not incidental behaviour.
    """

    @staticmethod
    def _write_card(path: Path, *, is_active: bool) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            "\n"
            "dyn:Card_X rdf:type dyn:JCParameterCard ;\n"
            f"    dyn:isActive \"{str(is_active).lower()}\"^^xsd:boolean .\n",
            encoding="utf-8",
        )

    _is_active_in_ttl = staticmethod(TestDeactivateOtherCards._is_active_in_ttl)

    def _tree(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        """Material tree with one active single-seed run and two idle ones."""
        mat_root = tmp_path / "A356"
        active = mat_root / "single_seed" / "PINN_A356_001"
        idle = mat_root / "single_seed" / "PINN_A356_002"
        ens = mat_root / "ensemble" / "PINN_A356_Ensemble_001"
        self._write_card(active / "PINN_A356_001_parameter_card.ttl", is_active=True)
        self._write_card(idle / "PINN_A356_002_parameter_card.ttl", is_active=False)
        self._write_card(
            ens / "PINN_A356_Ensemble_001_parameter_card.ttl", is_active=False,
        )
        return active, idle, ens

    def test_promote_flips_target_and_demotes_incumbent(self, tmp_path):
        active, idle, _ens = self._tree(tmp_path)
        demoted = cw.set_run_active(idle)
        assert demoted == 1
        assert self._is_active_in_ttl(
            idle / "PINN_A356_002_parameter_card.ttl") is True
        assert self._is_active_in_ttl(
            active / "PINN_A356_001_parameter_card.ttl") is False

    def test_promote_ensemble_demotes_single_seed_incumbent(self, tmp_path):
        active, _idle, ens = self._tree(tmp_path)
        assert cw.set_run_active(ens) == 1
        assert self._is_active_in_ttl(
            ens / "PINN_A356_Ensemble_001_parameter_card.ttl") is True
        assert self._is_active_in_ttl(
            active / "PINN_A356_001_parameter_card.ttl") is False

    def test_promote_repairs_a_multi_active_tree(self, tmp_path):
        # Two incumbents (hand edit / cross-machine merge) — promoting a
        # third card is also the repair path back to the singleton.
        active, idle, ens = self._tree(tmp_path)
        self._write_card(
            ens / "PINN_A356_Ensemble_001_parameter_card.ttl", is_active=True,
        )
        assert cw.set_run_active(idle) == 2
        assert self._is_active_in_ttl(
            active / "PINN_A356_001_parameter_card.ttl") is False
        assert self._is_active_in_ttl(
            ens / "PINN_A356_Ensemble_001_parameter_card.ttl") is False

    def test_clear_leaves_material_with_no_active_card(self, tmp_path):
        active, idle, _ens = self._tree(tmp_path)
        assert cw.set_run_active(active, active=False) == 0
        assert self._is_active_in_ttl(
            active / "PINN_A356_001_parameter_card.ttl") is False
        # Clearing never promotes a sibling by side effect.
        assert self._is_active_in_ttl(
            idle / "PINN_A356_002_parameter_card.ttl") is False

    def test_missing_card_ttl_raises(self, tmp_path):
        empty = tmp_path / "A356" / "single_seed" / "PINN_A356_003"
        empty.mkdir(parents=True)
        with pytest.raises(FileNotFoundError):
            cw.set_run_active(empty)

    def test_card_without_is_active_triple_raises(self, tmp_path):
        run = tmp_path / "A356" / "single_seed" / "PINN_A356_004"
        run.mkdir(parents=True)
        (run / "PINN_A356_004_parameter_card.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "\n"
            "dyn:Card_Y rdf:type dyn:JCParameterCard .\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="dyn:isActive"):
            cw.set_run_active(run)


# ============================================================================
# _finalize_ensemble_export — end-to-end folder reorg + URI rewrite
# ============================================================================

class TestFinalizeEnsembleExport:

    @staticmethod
    def _stage_ensemble_temp(temp: Path, *, n_seeds: int = 2) -> None:
        """Build a fake temp tree mimicking what EnsembleRunner emits.

        Layout:
        ``<temp>/calibration_activity.ttl`` — ensemble (placeholder URIs)
        ``<temp>/parameter_card.ttl``       — ensemble
        ``<temp>/training_card.json``       — ensemble
        ``<temp>/ensemble_summary/param_spread.csv``
        ``<temp>/seed_NN/calibration_activity.ttl`` — per-seed (placeholder URIs)
        ``<temp>/seed_NN/parameter_card.ttl``
        ``<temp>/seed_NN/training_card.json``
        ``<temp>/seed_NN/logs/epoch_metrics.csv``
        """
        # Ensemble root files
        seed_card_refs = " , ".join(
            f"dyn:_seed_{i}_CalibCard" for i in range(1, n_seeds + 1)
        )
        seed_activity_refs = " , ".join(
            f"dyn:_seed_{i}_CalibActivity" for i in range(1, n_seeds + 1)
        )
        (temp / "calibration_activity.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "\n"
            "dyn:_ensemble_CalibActivity rdf:type dyn:EnsembleCalibrationActivity ;\n"
            f"    prov:wasInformedBy {seed_activity_refs} ;\n"
            "    prov:generated dyn:_ensemble_CalibCard .\n",
            encoding="utf-8",
        )
        (temp / "parameter_card.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            "\n"
            "dyn:_ensemble_CalibCard rdf:type dyn:EnsembleParameterCard ;\n"
            f"    prov:hadMember {seed_card_refs} .\n",
            encoding="utf-8",
        )
        (temp / "training_card.json").write_text("{}", encoding="utf-8")

        ensemble_summary = temp / "ensemble_summary"
        ensemble_summary.mkdir()
        (ensemble_summary / "param_spread.csv").write_text(
            "param,median,iqr\nA,350.0,5.0\n", encoding="utf-8",
        )

        # Per-seed folders
        for i in range(1, n_seeds + 1):
            sd = temp / f"seed_{i:02d}"
            sd.mkdir()
            (sd / "calibration_activity.ttl").write_text(
                "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
                "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
                "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
                "\n"
                f"dyn:_seed_{i}_CalibActivity rdf:type dyn:JCCalibrationActivity ;\n"
                f"    prov:generated dyn:_seed_{i}_CalibCard .\n",
                encoding="utf-8",
            )
            (sd / "parameter_card.ttl").write_text(
                "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
                "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
                "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
                "\n"
                f"dyn:_seed_{i}_CalibCard rdf:type dyn:JCParameterCard ;\n"
                f"    prov:wasGeneratedBy dyn:_seed_{i}_CalibActivity .\n",
                encoding="utf-8",
            )
            (sd / "training_card.json").write_text("{}", encoding="utf-8")
            (sd / "logs").mkdir()
            (sd / "logs" / "epoch_metrics.csv").write_text(
                "epoch,loss\n0,1.0\n", encoding="utf-8",
            )

    @staticmethod
    def _make_state(temp: Path, *, n_seeds: int = 2) -> CalibrationState:
        return CalibrationState(
            material_name="A356",
            method_uri=METHOD_PINN,
            output_dir=temp,
            ensemble_enabled=True,
            ensemble_size=n_seeds,
            training_result=SimpleNamespace(
                seed_results=[SimpleNamespace() for _ in range(n_seeds)],
            ),
        )

    def test_per_seed_slots_allocated_under_single_seed(self, tmp_path):
        temp = tmp_path / "temp"
        temp.mkdir()
        self._stage_ensemble_temp(temp, n_seeds=2)
        state = self._make_state(temp, n_seeds=2)

        # Material root layout: <material>/ensemble/<run>/
        material_root = tmp_path / "calibration" / "A356"
        ensemble_dest = material_root / "ensemble" / "PINN_A356_Ensemble_001"
        ensemble_dest.mkdir(parents=True)

        cw._finalize_ensemble_export(state, ensemble_dest)

        # Two single_seed slots allocated and populated.
        seed_slots = sorted((material_root / "single_seed").iterdir())
        assert len(seed_slots) == 2
        for slot in seed_slots:
            assert slot.name.startswith("JCPINN_A356_")
            assert (slot / f"{slot.name}_calibration_activity.ttl").exists()
            assert (slot / f"{slot.name}_parameter_card.ttl").exists()
            assert (slot / "logs" / "epoch_metrics.csv").exists()

    def test_per_seed_slots_skip_held_numbers(self, tmp_path, monkeypatch):
        """A seed never takes a number a simulation still names; one scan."""
        temp = tmp_path / "temp"
        temp.mkdir()
        self._stage_ensemble_temp(temp, n_seeds=2)
        state = self._make_state(temp, n_seeds=2)
        material_root = tmp_path / "calibration" / "A356"
        (material_root / "single_seed" / "JCPINN_A356_001").mkdir(parents=True)
        sim = tmp_path / "specimens" / "S1" / "sim.ttl"
        sim.parent.mkdir(parents=True)
        sim.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "dyn:SIM_1 prov:used dyn:JCPINN_A356_002_CalibCard .\n",
            encoding="utf-8",
        )
        ensemble_dest = material_root / "ensemble" / "PINN_A356_Ensemble_001"
        ensemble_dest.mkdir(parents=True)
        scans = []
        real = cw._records_naming_runs
        monkeypatch.setattr(cw, "_records_naming_runs",
                            lambda *a, **k: scans.append(a) or real(*a, **k))

        cw._finalize_ensemble_export(state, ensemble_dest)

        names = sorted(p.name for p in (material_root / "single_seed").iterdir())
        assert names == ["JCPINN_A356_001", "JCPINN_A356_003", "JCPINN_A356_004"]
        assert len(scans) == 1

    def test_ensemble_root_files_copied_and_prefix_renamed(self, tmp_path):
        temp = tmp_path / "temp"
        temp.mkdir()
        self._stage_ensemble_temp(temp, n_seeds=2)
        state = self._make_state(temp, n_seeds=2)

        ensemble_dest = tmp_path / "calibration" / "A356" / "ensemble" / "PINN_A356_Ensemble_001"
        ensemble_dest.mkdir(parents=True)
        cw._finalize_ensemble_export(state, ensemble_dest)

        run = ensemble_dest.name
        assert (ensemble_dest / f"{run}_calibration_activity.ttl").exists()
        assert (ensemble_dest / f"{run}_parameter_card.ttl").exists()
        assert (ensemble_dest / f"{run}_training_card.json").exists()
        # Sub-folder content preserved.
        assert (ensemble_dest / "ensemble_summary" / "param_spread.csv").exists()

    def test_seed_directories_not_in_ensemble_dest(self, tmp_path):
        temp = tmp_path / "temp"
        temp.mkdir()
        self._stage_ensemble_temp(temp, n_seeds=2)
        state = self._make_state(temp, n_seeds=2)
        ensemble_dest = tmp_path / "calibration" / "A356" / "ensemble" / "PINN_A356_Ensemble_001"
        ensemble_dest.mkdir(parents=True)

        cw._finalize_ensemble_export(state, ensemble_dest)
        # The seed_NN/ subdirs do NOT bleed into the ensemble folder.
        for entry in ensemble_dest.iterdir():
            assert not entry.name.startswith("seed_"), entry

    def test_uri_rewrite_in_ensemble_ttls(self, tmp_path):
        temp = tmp_path / "temp"
        temp.mkdir()
        self._stage_ensemble_temp(temp, n_seeds=2)
        state = self._make_state(temp, n_seeds=2)
        ensemble_dest = tmp_path / "calibration" / "A356" / "ensemble" / "PINN_A356_Ensemble_001"
        ensemble_dest.mkdir(parents=True)

        cw._finalize_ensemble_export(state, ensemble_dest)
        run = ensemble_dest.name

        activity_ttl = (ensemble_dest / f"{run}_calibration_activity.ttl").read_text(
            encoding="utf-8",
        )
        assert "_ensemble_CalibActivity" not in activity_ttl
        assert "_seed_1_CalibActivity" not in activity_ttl
        assert f"{run}_CalibActivity" in activity_ttl
        # prov:wasInformedBy references the allocated seed URIs.
        for slot in (tmp_path / "calibration" / "A356" / "single_seed").iterdir():
            assert f"{slot.name}_CalibActivity" in activity_ttl

    def test_uri_rewrite_in_seed_ttls(self, tmp_path):
        temp = tmp_path / "temp"
        temp.mkdir()
        self._stage_ensemble_temp(temp, n_seeds=2)
        state = self._make_state(temp, n_seeds=2)
        ensemble_dest = tmp_path / "calibration" / "A356" / "ensemble" / "PINN_A356_Ensemble_001"
        ensemble_dest.mkdir(parents=True)

        cw._finalize_ensemble_export(state, ensemble_dest)

        for slot in (tmp_path / "calibration" / "A356" / "single_seed").iterdir():
            activity = (slot / f"{slot.name}_calibration_activity.ttl").read_text(
                encoding="utf-8",
            )
            assert "_seed_" not in activity
            assert f"{slot.name}_CalibActivity" in activity
            assert f"{slot.name}_CalibCard" in activity

    def test_ensemble_card_gets_mat224_links_when_predictions_cached(self, tmp_path):
        """Ensemble parameter card carries dyn:hasMAT224Table post-finalize.

        Runner writes the ensemble card before forward predictions
        exist, so the post-finalize injection in
        ``_finalize_ensemble_export`` is the only place these
        triples can land on the ensemble side.
        """
        temp = tmp_path / "temp"
        temp.mkdir()
        self._stage_ensemble_temp(temp, n_seeds=2)
        state = self._make_state(temp, n_seeds=2)
        # Page 10 forward predictions cached on state — drives
        # MAT_224 emission.
        state.forward_predictions = {1000: "p1", 5000: "p2"}

        ensemble_dest = tmp_path / "calibration" / "A356" / "ensemble" / "PINN_A356_Ensemble_001"
        ensemble_dest.mkdir(parents=True)
        cw._finalize_ensemble_export(state, ensemble_dest)

        run = ensemble_dest.name
        card_path = ensemble_dest / f"{run}_parameter_card.ttl"
        card_text = card_path.read_text(encoding="utf-8")
        # Two per-rate + one consolidated → 3 typed links.  Turtle
        # may collapse them under a single `dyn:hasMAT224Table` with
        # comma-separated objects, so count edges at the graph
        # level instead of via text.
        from rdflib import Graph, URIRef
        g = Graph()
        g.parse(str(card_path), format="turtle")
        card_uri = URIRef(f"https://dynamat.utep.edu/ontology#{run}_CalibCard")
        has_mat = URIRef("https://dynamat.utep.edu/ontology#hasMAT224Table")
        mat_uris = sorted(str(u) for u in g.objects(card_uri, has_mat))
        assert len(mat_uris) == 3
        assert f"{run}_CalibCard_MAT224_1000s" in card_text
        assert f"{run}_CalibCard_MAT224_5000s" in card_text
        assert f"{run}_CalibCard_MAT224_Table1" in card_text
        # MAT224Table type triples + file paths.
        assert "MAT224Table" in card_text
        assert "mat224/load_curve_1000s.csv" in card_text
        assert "mat224/mat224_table1.csv" in card_text

    def test_ensemble_card_no_mat224_links_without_predictions(self, tmp_path):
        """No-op when forward predictions never cached on state."""
        temp = tmp_path / "temp"
        temp.mkdir()
        self._stage_ensemble_temp(temp, n_seeds=2)
        state = self._make_state(temp, n_seeds=2)
        # state.forward_predictions left None.

        ensemble_dest = tmp_path / "calibration" / "A356" / "ensemble" / "PINN_A356_Ensemble_001"
        ensemble_dest.mkdir(parents=True)
        cw._finalize_ensemble_export(state, ensemble_dest)

        run = ensemble_dest.name
        card_ttl = (ensemble_dest / f"{run}_parameter_card.ttl").read_text(
            encoding="utf-8",
        )
        assert "hasMAT224Table" not in card_ttl

    def test_finalize_with_no_seed_subdirs_raises(self, tmp_path):
        temp = tmp_path / "temp"
        temp.mkdir()
        # Only root ensemble files, no seed_NN folders.
        (temp / "calibration_activity.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n", encoding="utf-8",
        )
        state = self._make_state(temp, n_seeds=0)
        ensemble_dest = tmp_path / "calibration" / "A356" / "ensemble" / "PINN_A356_Ensemble_001"
        ensemble_dest.mkdir(parents=True)
        with pytest.raises(ValueError, match="No seed_NN"):
            cw._finalize_ensemble_export(state, ensemble_dest)


class TestExportFailures:

    def test_no_training_result_raises(self, tmp_path):
        s = CalibrationState()
        with pytest.raises(ValueError, match="training result"):
            cw.export_calibration_session(s, ontology_manager=None, destination=tmp_path)

    def test_no_output_dir_raises(self, tmp_path):
        s = CalibrationState(training_result=SimpleNamespace(jc_params={"A": 1.0}))
        with pytest.raises(ValueError, match="output_dir"):
            cw.export_calibration_session(s, ontology_manager=None, destination=tmp_path)

    def test_vanished_output_dir_raises(self, tmp_path):
        s = CalibrationState(
            training_result=SimpleNamespace(jc_params={"A": 1.0}),
            output_dir=tmp_path / "does_not_exist",
        )
        with pytest.raises(ValueError, match="no longer exists"):
            cw.export_calibration_session(s, ontology_manager=None, destination=tmp_path / "dest")


# ============================================================================
# dyn:hasUncertaintySource resolution
# ============================================================================

from dynamat.models.calibration.io.ttl_writer import uncertainty_source  # noqa: E402


class TestUncertaintySource:
    """Which estimator stamp rides on the published standard errors.

    The resolver lives in ``dynamat.models.calibration.io.ttl_writer``
    (``uncertainty_source``) since 2026-10-19; the card-data case below
    pins that this writer still stamps it.

    The Fit path names its own estimator; the PINN path instead reports
    the basis ``HessianUncertainty`` fell back to, so the writer owns the
    translation.  Getting this wrong is silent: a cluster-robust SE with
    no stamp reads, by the ontology's documented convention for an absent
    marker on a PINN card, as the i.i.d. curvature bar it supersedes -- a
    50-80x misread with nothing to warn on.
    """

    def test_cluster_robust_basis_maps_to_the_card_vocabulary(self):
        assert uncertainty_source(
            {"uncertainty_basis": "cluster_robust"},
        ) == "cluster_robust"

    def test_iid_curvature_basis_maps_to_hessian(self):
        """``iid_curvature`` is the estimator the ontology calls "hessian"."""
        assert uncertainty_source(
            {"uncertainty_basis": "iid_curvature"},
        ) == "hessian"

    def test_explicit_source_wins_over_basis(self):
        """The Fit ensemble sets the source outright; never second-guess it."""
        assert uncertainty_source({
            "uncertainty_source": "bootstrap",
            "uncertainty_basis": "iid_curvature",
        }) == "bootstrap"

    def test_absent_on_both_yields_empty_not_a_guess(self):
        """Writers omit the triple rather than assert an estimator."""
        assert uncertainty_source({}) == ""
        assert uncertainty_source({"standard_errors": {"A": 1.0}}) == ""

    def test_card_data_carries_the_stamp_for_a_pinn_run(self):
        state = CalibrationState(
            material_uri=DYN_NS + "SS316",
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            uncertainty={
                "standard_errors": {"A": 26.8},
                "uncertainty_basis": "cluster_robust",
            },
        )
        data = cw._build_card_data(created_by=_CREATOR, state=state, activity_id="A", card_id="C")
        assert data["uncertainty_source"] == "cluster_robust"


class TestBuildJsonDataUncertaintyAudit:
    """The audit trail the TTL card has no room for.

    A card publishes one number per parameter.  Reproducing a
    pre-2026-08-25 figure, or quoting a t(G-1) interval, needs the
    superseded bar and G -- neither recoverable from the card.
    """

    @staticmethod
    def _state(uncertainty):
        return CalibrationState(
            material_uri=DYN_NS + "SS316",
            method_uri=METHOD_PINN,
            training_config=SimpleNamespace(seed=1),
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            uncertainty=uncertainty,
            dataset=SimpleNamespace(
                jc_bounds=SimpleNamespace(source_uri="dyn:B", names=lambda: []),
                tests=[],
            ),
        )

    def test_curvature_bar_and_cluster_count_survive_to_disk(self):
        import numpy as np

        state = self._state({
            "standard_errors": {"A": 26.8},
            "standard_errors_curvature": {"A": 0.536},
            "uncertainty_basis": "cluster_robust",
            "n_clusters": 22,
            "robust_correlation_matrix": np.eye(2),
        })
        data = cw._build_json_data(
            state=state, method_label="PINN", timestamp="ts",
        )
        assert data["standard_errors"] == {"A": 26.8}
        assert data["standard_errors_curvature"] == {"A": 0.536}
        assert data["uncertainty_basis"] == "cluster_robust"
        assert data["n_clusters"] == 22
        assert data["uncertainty_source"] == "cluster_robust"
        assert data["robust_correlation_matrix"] is not None

    def test_fit_run_gains_no_null_audit_keys(self):
        """The Fit path has no curvature twin -- absent, not None."""
        state = self._state({
            "standard_errors": {"A": 5.0},
            "uncertainty_source": "bootstrap",
        })
        data = cw._build_json_data(
            state=state, method_label="SimplifiedFit", timestamp="ts",
        )
        assert data["uncertainty_source"] == "bootstrap"
        for key in ("standard_errors_curvature", "uncertainty_basis",
                    "n_clusters", "robust_correlation_matrix"):
            assert key not in data


# ============================================================================
# A stored ensemble that is written again without computing
# ============================================================================

class TestRunFactsKeepTheParent:
    """A run written again in place keeps its parent card as it was read then."""

    def test_derivation_and_its_checksum_come_back(self, tmp_path, ontology_manager):
        from rdflib import Graph, URIRef

        from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter
        from dynamat.ontology.payload_checksum import read_derivations

        writer = CalibrationTTLWriter(ontology_manager)
        card = {"created_by": _CREATOR, "card_id": "R_CalibCard", "material_uri": "dyn:SS316",
                "jc_params": {"A": 300.0, "B": 900.0, "n": 0.5, "C": 0.02, "m": 1.0}}
        path = tmp_path / "R_parameter_card.ttl"
        writer.write_parameter_card(
            {**card, "parent_card_uri": "dyn:P_CalibCard", "parent_card_digest": "e1" * 32}, path)
        with cw._run_facts_kept(tmp_path, "R_"):
            # The rewrite knows of no parent, or of the parent as it is today.
            writer.write_parameter_card(
                {**card, "parent_card_uri": "dyn:P_CalibCard", "parent_card_digest": "e2" * 32},
                path)
        g = Graph().parse(path, format="turtle")
        assert read_derivations(g, URIRef(DYN_NS + "R_CalibCard")) == {
            DYN_NS + "P_CalibCard": "e1" * 32}


def _ranges(strain, rate, tstar):
    """An ``applicability`` payload: the three ranges, as ``(lower, upper)``."""
    return [
        {"property": prop, "quantity_kind": kind, "lower": span[0], "upper": span[1],
         "unit": unit}
        for prop, kind, unit, span in (
            ("dyn:hasApplicableStrainRange", "qkdv:DimensionlessRatio", "unit:UNITLESS", strain),
            ("dyn:hasApplicableStrainRateRange", "qkdv:StrainRate", "unit:PER-SEC", rate),
            ("dyn:hasApplicableTstarRange", "qkdv:DimensionlessRatio", "unit:UNITLESS", tstar),
        )
    ]


def _read_ranges(graph, card):
    """``{property local name: (lower, upper)}`` off a card."""
    from rdflib import URIRef

    qudt = "http://qudt.org/schema/qudt/"
    out = {}
    for name in ("hasApplicableStrainRange", "hasApplicableStrainRateRange",
                 "hasApplicableTstarRange"):
        node = graph.value(card, URIRef(DYN_NS + name))
        if node is not None:
            out[name] = (float(graph.value(node, URIRef(qudt + "lowerBound"))),
                         float(graph.value(node, URIRef(qudt + "upperBound"))))
    return out


class TestRewriteKeepsWhatTheCardRestsOn:
    """A card written again in place keeps its ranges and, while its values
    hold, the MAT_224 tables generated from them.

    The rewrite computes the ranges again from the test files as they are
    today, and runs no forward solver, so it writes no MAT_224 table.  Until
    2026-12-22 a re-save changed the ranges of 58 of the 78 SS316 single-seed
    runs and dropped the 8 table links of JCPINN_SS316_010.
    """

    _PARAMS = {"A": 300.0, "B": 900.0, "n": 0.5, "C": 0.02, "m": 1.0}
    _STORED = _ranges((0.002000786, 0.31), (1100.0, 4200.0), (0.0, 0.1))
    _TODAY = _ranges((0.002000946, 0.31), (1100.0, 4300.0), (0.0, 0.1))
    _TABLE = {"uri": "R_MAT224_Table1", "label": "MAT_224 table 1",
              "path": "mat224/mat224_table1.csv"}

    @pytest.fixture
    def card(self, tmp_path, ontology_manager):
        """Write the stored card; return ``rewrite(**changes)`` and the card URI."""
        from rdflib import URIRef

        from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter

        writer = CalibrationTTLWriter(ontology_manager)
        stored = {"created_by": _CREATOR, "card_id": "R_CalibCard", "material_uri": "dyn:SS316",
                  "jc_params": self._PARAMS, "applicability": self._STORED,
                  "mat224_tables": [self._TABLE]}
        path = tmp_path / "R_parameter_card.ttl"
        writer.write_parameter_card(stored, path)

        def rewrite(**changes):
            with cw._run_facts_kept(tmp_path, "R_"):
                writer.write_parameter_card(
                    {**stored, "applicability": self._TODAY, "mat224_tables": [], **changes},
                    path)
            from rdflib import Graph

            return Graph().parse(path, format="turtle")

        return rewrite, URIRef(DYN_NS + "R_CalibCard")

    def test_the_stored_ranges_come_back(self, card):
        rewrite, uri = card
        g = rewrite()
        assert _read_ranges(g, uri) == {
            "hasApplicableStrainRange": (0.002000786, 0.31),
            "hasApplicableStrainRateRange": (1100.0, 4200.0),
            "hasApplicableTstarRange": (0.0, 0.1),
        }

    def test_the_tables_come_back_while_the_values_hold(self, card):
        from rdflib import Literal, URIRef
        from rdflib.namespace import RDF, RDFS

        rewrite, uri = card
        g = rewrite()
        table = URIRef(DYN_NS + "R_MAT224_Table1")
        assert (uri, URIRef(DYN_NS + "hasMAT224Table"), table) in g
        # The table keeps its node: what it is and where its file is.
        assert (table, RDF.type, URIRef(DYN_NS + "MAT224Table")) in g
        assert (table, RDFS.label, Literal("MAT_224 table 1", lang="en")) in g
        assert str(g.value(table, URIRef(DYN_NS + "hasFilePath"))) == "mat224/mat224_table1.csv"

    def test_a_table_the_rewrite_wrote_joins_them(self, card):
        from rdflib import URIRef

        rewrite, uri = card
        g = rewrite(mat224_tables=[{"uri": "R_MAT224_1000s",
                                    "path": "mat224/load_curve_1000s.csv"}])
        assert set(g.objects(uri, URIRef(DYN_NS + "hasMAT224Table"))) == {
            URIRef(DYN_NS + "R_MAT224_Table1"), URIRef(DYN_NS + "R_MAT224_1000s")}

    def test_the_tables_are_dropped_once_the_values_change(self, card, caplog):
        from rdflib import URIRef

        rewrite, uri = card
        with caplog.at_level(logging.WARNING):
            g = rewrite(jc_params={**self._PARAMS, "A": 310.0})
        assert (uri, URIRef(DYN_NS + "hasMAT224Table"), None) not in g
        assert (URIRef(DYN_NS + "R_MAT224_Table1"), None, None) not in g
        assert any("R_MAT224_Table1" in r.getMessage() for r in caplog.records)


class TestEnsembleRebuildKeepsTheRun:
    """A rebuild trains nothing: only the modification stamps change.

    The ensemble is written by the real :class:`EnsembleRunner` writers on
    one day by its owner, then rebuilt later by someone else, on other code,
    after one test file changed and one test was added.
    """

    _RUN = "JCPINN_SS316_Ensemble_001"
    _OWNER = "dyn:User_Owner"
    _REBUILDER = "dyn:User_Rebuilder"
    _RUN_DAY = datetime(2026, 8, 5, 17, 58, 36)
    _REBUILD_DAY = datetime(2026, 12, 18, 9, 0, 0)
    _RUNNING = "0123456789abcdef0123456789abcdef01234567"
    _STORED = "fedcba9876543210fedcba9876543210fedcba98"

    @pytest.fixture
    def on(self, monkeypatch):
        """``on(moment)`` sets the clock of the ensemble writer."""
        from dynamat.models.calibration.pinn.ensemble import runner as R

        return lambda moment: monkeypatch.setattr(
            R, "datetime", SimpleNamespace(now=lambda: moment))

    @pytest.fixture
    def ensemble(self, tmp_path, monkeypatch, ontology_manager, pin_code, on):
        """Write the stored ensemble; return (root, rebuild)."""
        from rdflib import Graph, Literal, URIRef
        from rdflib.namespace import RDFS

        from dynamat.code_version import CodeState
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        from dynamat.models.calibration.pinn.ensemble import runner as R
        from dynamat.models.calibration.pinn.ensemble import snapshot as S

        params = {"A": 280.0, "B": 900.0, "n": 0.6, "C": 0.02, "m": 1.0}
        seeds = [
            R.SeedResult(
                seed=i, seed_index=i, label=f"seed_{i:02d}",
                training_result=SimpleNamespace(
                    jc_params=params, converged=True, convergence_epoch=10),
                assessment={}, uncertainty={"standard_errors": {}},
                output_dir=tmp_path, activity_id=f"JCPINN_SS316_00{i}_CalibActivity",
                card_id=f"JCPINN_SS316_00{i}_CalibCard",
            ) for i in (1, 2, 3)
        ]
        result = R.EnsembleResult(
            seed_results=seeds, consensus_params=params,
            consensus_se=dict.fromkeys(params, 0.1),
            param_iqr=dict.fromkeys(params, 0.1), param_spread=0.1,
            surface_uncertainty=1.0, adequacy_concordance=1.0,
            median_seed_index=0, output_dir=tmp_path,
            activity_id=f"{self._RUN}_CalibActivity",
            card_id=f"{self._RUN}_CalibCard",
        )
        dataset = SimpleNamespace(
            material_name="SS316", material_uri="dyn:SS316", model=None,
            edot_ref=1.0, strain_range=(0.0, 0.2),
            strain_rate_range=(1e3, 4e3), T_star_range=(0.0, 0.1),
            jc_bounds=SimpleNamespace(source_uri=f"{DYN_NS}SS316_JCBounds_001"),
        )
        training = TrainingConfig()

        def load_tests(**digests):
            """The tests as loaded at that moment: name -> file checksum."""
            dataset.tests = [
                SimpleNamespace(test_uri=f"{DYN_NS}{name}") for name in digests]
            dataset.used_files = lambda: {
                f"{DYN_NS}{name}_processed_csv": digest * 64
                for name, digest in digests.items() if digest}

        # The seed cards have their own rewrite, tested in test_snapshot.py.
        monkeypatch.setattr(S, "rewrite_seed_cards", lambda *_a, **_k: [])

        def write(*, staged=False, code=None, parent=None, checksum="a"):
            root = tmp_path / self._RUN
            load_tests(T1=checksum, T2=checksum)
            pin_code(code)
            on(self._RUN_DAY)
            R.EnsembleRunner(
                dataset,
                R.EnsembleConfig(n_seeds=3, seeds=[1, 2, 3], training_config=training),
                root, ontology_manager=ontology_manager, created_by=self._OWNER,
                run_name=None if staged else self._RUN, parent_card_uri=parent,
            )._write_ensemble_outputs(result, [])
            # Someone noted something on both records since.
            for path in root.glob("*.ttl"):
                graph = Graph().parse(path, format="turtle")
                local = "CalibActivity" if "activity" in path.name else "CalibCard"
                graph.add((URIRef(f"{DYN_NS}{self._RUN}_{local}"), RDFS.comment,
                           Literal("Links added afterwards.")))
                graph.serialize(path, format="turtle")
            return root

        def rebuild(root, selection=None, seeds=()):
            pin_code(CodeState(self._RUNNING))
            on(self._REBUILD_DAY)
            load_tests(T1="b", T2="a", T3="c")
            # Today's files give other ranges than the run read.
            dataset.strain_range = (0.0, 0.25)
            # Automatic resolution finds a newer card today.
            dataset.jc_bounds = SimpleNamespace(source_uri=f"{DYN_NS}SS316_JCBounds_002")
            state = SimpleNamespace(
                training_result=result, output_dir=root, dataset=dataset,
                training_config=training, model=None,
                build_calibration_config_dict=lambda: dict(selection or {}),
            )
            bundle = SimpleNamespace(
                requested_stage="final", surface_grid_data=[], stage_summary=lambda: "",
                seeds=list(seeds))
            cw.rewrite_ensemble_artefacts(
                state, ontology_manager, bundle,
                run_name=self._RUN, created_by=self._REBUILDER)

        return write, rebuild

    def _read(self, root, basename, staged=False):
        """(graph without its modification stamps, modifier, modified date)."""
        from rdflib import Graph, URIRef

        path = root / (basename if staged else f"{self._RUN}_{basename}")
        graph = Graph().parse(path, format="turtle")
        stamps = {}
        for name in ("hasModifiedBy", "hasModifiedDate"):
            ((_s, _p, value),) = graph.triples((None, URIRef(DYN_NS + name), None))
            stamps[name] = str(value).removeprefix(DYN_NS)
            graph.remove((None, URIRef(DYN_NS + name), None))
        return graph, stamps["hasModifiedBy"], stamps["hasModifiedDate"]

    @pytest.mark.parametrize("staged", [False, True])
    @pytest.mark.parametrize("stored", ["clean", "uncommitted", None])
    def test_only_the_modification_stamps_change(self, ensemble, stored, staged):
        from rdflib.compare import isomorphic

        from dynamat.code_version import CodeState

        write, rebuild = ensemble
        root = write(
            staged=staged, parent="dyn:JCPINN_SS316_099_CalibCard",
            code=stored and CodeState(self._STORED, stored == "uncommitted"),
            # A run written before the platform recorded inputs or commits
            # has neither; the rebuild must not invent them.
            checksum=stored and "a",
        )
        names = ("calibration_activity.ttl", "parameter_card.ttl")
        before = {name: self._read(root, name, staged) for name in names}

        rebuild(root)

        for name in names:
            graph, modifier, modified = self._read(root, name, staged)
            assert isomorphic(graph, before[name][0]), name
            assert before[name][1] == "User_Owner"
            assert modifier == "User_Rebuilder"
            assert modified == self._REBUILD_DAY.isoformat()

    def test_each_member_card_keeps_what_it_rests_on(
        self, ensemble, tmp_path, monkeypatch, ontology_manager,
    ):
        """The seed-card rewrite writes each member's card afresh; the comment,
        the stored ranges and, at unchanged values, the tables come back."""
        from rdflib import Graph, Literal, URIRef
        from rdflib.namespace import RDFS

        from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter
        from dynamat.models.calibration.pinn.ensemble import snapshot as S

        write, rebuild = ensemble
        root = write()
        member = tmp_path / "JCPINN_SS316_001"
        member.mkdir()
        path = member / "JCPINN_SS316_001_parameter_card.ttl"
        uri = URIRef(DYN_NS + "JCPINN_SS316_001_CalibCard")
        writer = CalibrationTTLWriter(ontology_manager)
        stored = {"created_by": self._OWNER, "card_id": "JCPINN_SS316_001_CalibCard",
                  "material_uri": "dyn:SS316",
                  "jc_params": {"A": 280.0, "B": 900.0, "n": 0.6, "C": 0.02, "m": 1.0},
                  "applicability": _ranges((0.0, 0.2), (1e3, 4e3), (0.0, 0.1)),
                  "mat224_tables": [{"uri": "JCPINN_SS316_001_MAT224_Table1",
                                     "path": "mat224/mat224_table1.csv"}]}
        writer.write_parameter_card(stored, path)
        graph = Graph().parse(path, format="turtle")
        graph.add((uri, RDFS.comment, Literal("Noted afterwards.")))
        graph.serialize(path, format="turtle")

        def rewrite_seed_cards(*_args, **_kwargs):
            writer.write_parameter_card({
                **stored, "applicability": _ranges((0.0, 0.25), (1e3, 4e3), (0.0, 0.1)),
                "mat224_tables": []}, path)
            return [path]

        monkeypatch.setattr(S, "rewrite_seed_cards", rewrite_seed_cards)
        rebuild(root, seeds=[SimpleNamespace(seed_dir=member)])

        g = Graph().parse(path, format="turtle")
        assert _read_ranges(g, uri)["hasApplicableStrainRange"] == (0.0, 0.2)
        assert (uri, RDFS.comment, Literal("Noted afterwards.")) in g
        assert (uri, URIRef(DYN_NS + "hasMAT224Table"),
                URIRef(DYN_NS + "JCPINN_SS316_001_MAT224_Table1")) in g

    def test_what_the_activity_keeps(self, ensemble):
        # The same rule by name: who ran it, when, on which files and card.
        from rdflib.namespace import PROV, RDFS

        from dynamat.ontology.payload_checksum import read_used_files

        write, rebuild = ensemble
        root = write(code=None)
        rebuild(root)
        graph, _by, _date = self._read(root, "calibration_activity.ttl")
        activity = next(graph.subjects(PROV.startedAtTime))
        values = {str(p).removeprefix(DYN_NS): str(o).removeprefix(DYN_NS)
                  for p, o in graph.predicate_objects(activity)}
        run_day = self._RUN_DAY.isoformat()
        assert values[str(PROV.startedAtTime)] == run_day
        assert values["hasCreatedDate"] == run_day
        assert values["hasCreatedBy"] == values["hasUser"] == "User_Owner"
        assert values["usedJCBounds"] == "SS316_JCBounds_001"
        assert values[str(RDFS.comment)] == "Links added afterwards."
        assert "hasAppCommit" not in values
        assert {str(t).removeprefix(DYN_NS)
                for t in graph.objects(activity, PROV.wasInformedBy)} >= {"T1", "T2"}
        assert set(read_used_files(graph, activity).values()) == {"a" * 64}
        # The usages the writer had put there are gone, not orphaned.
        assert len(list(graph.subjects(PROV.entity))) == 2

    def test_a_rebuild_records_how_the_tests_were_chosen(self, ensemble):
        from rdflib import URIRef

        write, rebuild = ensemble
        root = write()
        rebuild(root, {"batch_uris": ["dyn:BatchA"], "excluded_test_uris": ["dyn:T3"]})
        graph, _by, _date = self._read(root, "calibration_activity.ttl")
        chosen = {str(p).removeprefix(DYN_NS): str(o).removeprefix(DYN_NS)
                  for config in graph.objects(None, URIRef(DYN_NS + "hasCalibrationConfig"))
                  for p, o in graph.predicate_objects(config)}
        assert chosen["hasSpecimenBatchFilter"] == "BatchA"
        assert chosen["hasExcludedTest"] == "T3"
