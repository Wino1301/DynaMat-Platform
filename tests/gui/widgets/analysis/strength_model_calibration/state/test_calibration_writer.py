"""Unit tests for dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer.

Pure helpers from the calibration export pipeline. Tests focus on:

- Path resolution (``resolve_calibration_destination`` +
  ``_material_slug`` + ``_next_run_sequence``) with ``tmp_path``.
- Dict builders (``_build_activity_data``, ``_build_card_data``,
  ``_build_json_data``, ``_build_optimizer_block``,
  ``_build_applicability``, ``_build_analysis_files``).
- Method-label dispatch (``_resolve_method_label``) +
  seed extraction (``_resolve_seed``) + DQV metric reshape
  (``_derive_dqv_metrics``).
- ``_copy_tree`` shutil wrapper.
- ``export_calibration_session`` ``ValueError`` paths (no training
  result, missing output_dir, vanished output_dir).

Validates that:
- ``_material_slug`` keeps alphanumerics + dash + underscore;
  collapses whitespace to underscore; drops everything else; falls
  back to ``"unknown"`` for None / empty / sanitised-empty input.
- ``_method_prefix`` maps PINN -> ``"JCPINN"``, SimplifiedFit ->
  ``"JCFIT"``; unknown method labels fall back to ``"JCPINN"``.
- ``_next_run_sequence`` returns 1 when the material directory
  doesn't exist; otherwise returns ``max(existing seq) + 1``;
  ignores directories with foreign prefixes or dates.
- ``resolve_calibration_destination`` builds
  ``<base>/<slug>/<prefix>_<YYYY-MM-DD>_<NNN>`` and the resulting
  path does NOT yet exist on disk.
- ``_resolve_method_label`` matches ``METHOD_PINN`` ->
  ``"JCPINN"``, ``METHOD_SIMPLIFIED_FIT`` -> ``"SimplifiedFit"``,
  unknown -> ``"JCPINN"`` with a warning.
- ``_resolve_seed`` returns ``config.seed`` (coerced to int) when
  present, 0 otherwise.
- ``_build_applicability`` emits up to three condition dicts
  matching the documented strain / strain_rate / T_star ranges
  with the correct quantity-kind + unit URIs; missing dataset
  attributes drop the corresponding entry; ``None`` dataset
  returns ``[]``.
- ``_build_analysis_files`` returns three dicts referencing the
  documented filenames (calibration_activity.ttl, parameter_card.ttl,
  training_card.json).
- ``_derive_dqv_metrics`` maps each summary key to its DQV URI and
  skips entries whose value is missing.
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
# _method_prefix
# ============================================================================

class TestMethodPrefix:

    def test_pinn(self):
        s = CalibrationState(method_uri=METHOD_PINN)
        assert cw._method_prefix(s) == "JCPINN"

    def test_simplified_fit(self):
        s = CalibrationState(method_uri=METHOD_SIMPLIFIED_FIT)
        assert cw._method_prefix(s) == "JCFIT"

    def test_unknown_falls_back_to_jcpinn(self):
        s = CalibrationState(method_uri="dyn:UnknownMethod")
        assert cw._method_prefix(s) == "JCPINN"


# ============================================================================
# _resolve_method_label
# ============================================================================

class TestResolveMethodLabel:

    def test_pinn(self):
        s = CalibrationState(method_uri=METHOD_PINN)
        assert cw._resolve_method_label(s) == "JCPINN"

    def test_simplified(self):
        s = CalibrationState(method_uri=METHOD_SIMPLIFIED_FIT)
        assert cw._resolve_method_label(s) == "SimplifiedFit"

    def test_unknown_logs_warning_and_returns_pinn(self, caplog):
        s = CalibrationState(method_uri="dyn:Mystery")
        with caplog.at_level(logging.WARNING):
            assert cw._resolve_method_label(s) == "JCPINN"
        assert any("JCPINN" in r.message for r in caplog.records)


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
            missing, "JCPINN", "SS316", ensemble=False,
        ) == 1

    def test_empty_dir_returns_one(self, tmp_path):
        run_dir = tmp_path / "SS316" / "single_seed"
        run_dir.mkdir(parents=True)
        assert cw._next_run_sequence(
            run_dir, "JCPINN", "SS316", ensemble=False,
        ) == 1

    def test_increments_past_max(self, tmp_path):
        run_dir = tmp_path / "SS316" / "single_seed"
        run_dir.mkdir(parents=True)
        (run_dir / "JCPINN_SS316_001").mkdir()
        (run_dir / "JCPINN_SS316_002").mkdir()
        (run_dir / "JCPINN_SS316_005").mkdir()
        assert cw._next_run_sequence(
            run_dir, "JCPINN", "SS316", ensemble=False,
        ) == 6

    def test_ignores_foreign_prefix(self, tmp_path):
        run_dir = tmp_path / "SS316" / "single_seed"
        run_dir.mkdir(parents=True)
        (run_dir / "JCPINN_SS316_001").mkdir()
        (run_dir / "JCFIT_SS316_005").mkdir()  # different prefix
        # Only JCPINN_SS316_001 counts -> next is 2
        assert cw._next_run_sequence(
            run_dir, "JCPINN", "SS316", ensemble=False,
        ) == 2

    def test_ignores_foreign_material(self, tmp_path):
        # Replaces the old test_ignores_foreign_date — date was dropped
        # from the naming, but materials still need to be filtered so
        # a stray A356 entry doesn't bump the SS316 counter.  In
        # practice each material has its own sub-tree so this branch
        # is defensive, not load-bearing.
        run_dir = tmp_path / "shared" / "single_seed"
        run_dir.mkdir(parents=True)
        (run_dir / "JCPINN_A356_005").mkdir()  # different material
        assert cw._next_run_sequence(
            run_dir, "JCPINN", "SS316", ensemble=False,
        ) == 1

    def test_ignores_non_directories(self, tmp_path):
        run_dir = tmp_path / "SS316" / "single_seed"
        run_dir.mkdir(parents=True)
        (run_dir / "JCPINN_SS316_007.txt").write_text("not a dir")
        assert cw._next_run_sequence(
            run_dir, "JCPINN", "SS316", ensemble=False,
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
        (single_dir / "JCPINN_SS316_Ensemble_005").mkdir()
        assert cw._next_run_sequence(
            single_dir, "JCPINN", "SS316", ensemble=False,
        ) == 1

    def test_ensemble_naming_pattern(self, tmp_path):
        ensemble_dir = tmp_path / "SS316" / "ensemble"
        ensemble_dir.mkdir(parents=True)
        (ensemble_dir / "JCPINN_SS316_Ensemble_001").mkdir()
        (ensemble_dir / "JCPINN_SS316_Ensemble_003").mkdir()
        assert cw._next_run_sequence(
            ensemble_dir, "JCPINN", "SS316", ensemble=True,
        ) == 4


# ============================================================================
# resolve_calibration_destination
# ============================================================================

class TestResolveDestination:
    """Layout: ``<base>/<material>/{single_seed,ensemble}/<run>``.

    Single-seed runs land under ``single_seed/`` with name
    ``JCPINN_<material>_<NNN>``.  Ensemble runs land under
    ``ensemble/`` with name ``JCPINN_<material>_Ensemble_<NNN>``.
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

    def test_simplified_fit_uses_jcfit_prefix(self, tmp_path):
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
# _build_applicability
# ============================================================================

class TestBuildApplicability:

    def test_none_dataset_returns_empty_list(self):
        assert cw._build_applicability(None) == []

    def test_full_dataset_three_conditions(self):
        dataset = SimpleNamespace(
            strain_range=(0.0, 0.5),
            strain_rate_range=(100.0, 5000.0),
            T_star_range=(0.0, 0.6),
        )
        result = cw._build_applicability(dataset)
        assert len(result) == 3
        # Quantity kinds documented in the source
        kinds = [c["quantity_kind"] for c in result]
        assert "qkdv:DimensionlessRatio" in kinds
        assert "qkdv:StrainRate" in kinds

    def test_strain_range_block(self):
        dataset = SimpleNamespace(strain_range=(0.0, 0.5))
        result = cw._build_applicability(dataset)
        assert len(result) == 1
        block = result[0]
        assert block["quantity_kind"] == "qkdv:DimensionlessRatio"
        assert block["lower"] == 0.0
        assert block["upper"] == 0.5
        assert block["unit"] == "unit:UNITLESS"

    def test_strain_rate_block(self):
        dataset = SimpleNamespace(strain_rate_range=(100.0, 5000.0))
        result = cw._build_applicability(dataset)
        assert len(result) == 1
        assert result[0]["quantity_kind"] == "qkdv:StrainRate"
        assert result[0]["unit"] == "unit:PER-SEC"

    def test_partial_dataset_skips_missing(self):
        # Only strain_range — strain_rate / T_star absent
        dataset = SimpleNamespace(strain_range=(0.0, 0.5))
        assert len(cw._build_applicability(dataset)) == 1


# ============================================================================
# _build_analysis_files
# ============================================================================

class TestBuildAnalysisFiles:
    """Returns top-level deliverables + sub-folder pointers.

    Post-folder-restructure: the activity carries
    - 4 per-file deliverables (activity TTL, parameter card TTL,
      training card JSON, checkpoint_final.pt)
    - 4 sub-folder pointers (surfaces/, logs/, assessment/, mat224/)
    Paths are relative (not absolute) so the TTL survives the
    temp → destination copy.
    """

    def test_returns_eight_entries(self, tmp_path):
        result = cw._build_analysis_files("Activity_X", tmp_path)
        assert len(result) == 8

    def test_top_level_deliverables_present_with_legacy_no_prefix(self, tmp_path):
        # Without ``run_name`` the helper falls back to bare names
        # (legacy path retained for callers that haven't migrated).
        result = cw._build_analysis_files("Activity_X", tmp_path)
        paths = [d["path"] for d in result]
        assert "calibration_activity.ttl" in paths
        assert "parameter_card.ttl" in paths
        assert "training_card.json" in paths
        assert "checkpoint_final.pt" in paths

    def test_sub_folder_pointers_present(self, tmp_path):
        result = cw._build_analysis_files("Activity_X", tmp_path)
        paths = [d["path"] for d in result]
        assert "surfaces/" in paths
        assert "logs/" in paths
        assert "assessment/" in paths
        assert "mat224/" in paths

    def test_run_name_prefixes_top_level_files_only(self, tmp_path):
        result = cw._build_analysis_files(
            "Activity_X", tmp_path, run_name="JCPINN_SS316_001",
        )
        paths = {d["path"] for d in result}
        # Top-level files get the prefix.
        assert "JCPINN_SS316_001_calibration_activity.ttl" in paths
        assert "JCPINN_SS316_001_parameter_card.ttl" in paths
        assert "JCPINN_SS316_001_training_card.json" in paths
        assert "JCPINN_SS316_001_checkpoint_final.pt" in paths
        # Sub-folder pointers stay un-prefixed — folder names are
        # stable across all runs in the material's tree.
        assert "surfaces/" in paths
        assert "logs/" in paths

    def test_paths_are_relative(self, tmp_path):
        result = cw._build_analysis_files("Activity_X", tmp_path)
        # No entry should be an absolute path — they're written as
        # plain strings relative to wherever the TTL lives.
        for d in result:
            assert not Path(d["path"]).is_absolute(), (
                f"AnalysisFile path leaked absolute: {d['path']}"
            )

    def test_activity_id_propagates_to_uris(self, tmp_path):
        result = cw._build_analysis_files("Act123", tmp_path)
        uris = [d["uri"] for d in result]
        assert all(uri.startswith("Act123_") for uri in uris)

    def test_dict_keys_are_uri_label_path_only(self, tmp_path):
        # Post-0fb43e5: vis_type / format are intentionally omitted.
        # The writer derives both from the file extension via its
        # _FORMAT_BY_EXT / _DEFAULT_VIS_BY_EXT tables; the earlier
        # "metadata" string tag failed SHACL (gui:hasVisualizationType
        # requires an IRI, not a literal).
        result = cw._build_analysis_files("Act", tmp_path)
        for d in result:
            assert set(d.keys()) == {"uri", "label", "path"}


# ============================================================================
# _derive_dqv_metrics
# ============================================================================

class TestDeriveDqvMetrics:

    def test_empty_summary_returns_empty(self):
        assert cw._derive_dqv_metrics({}) == []

    def test_documented_keys_map_to_uris(self):
        summary = {
            "RMSE_median": 12.5,
            "NRMSE_median": 0.05,
            "CCC_median": 0.95,
            "mean_bias_median": -0.1,
            "max_abs_error_median": 25.0,
            "rho_e_median": 0.02,
        }
        result = cw._derive_dqv_metrics(summary)
        assert len(result) == 6
        # Verify each documented mapping
        by_uri = {d["metric_uri"]: d["value"] for d in result}
        assert by_uri["dyn:RMSEMetric"] == 12.5
        assert by_uri["dyn:NRMSEMetric"] == 0.05
        assert by_uri["dyn:CCCMetric"] == 0.95
        assert by_uri["dyn:MeanBiasMetric"] == -0.1
        assert by_uri["dyn:MaxAbsErrorMetric"] == 25.0
        assert by_uri["dyn:ResidualAutocorrDataMetric"] == 0.02

    def test_partial_summary_only_emits_present_keys(self):
        result = cw._derive_dqv_metrics({"RMSE_median": 5.0})
        assert len(result) == 1
        assert result[0]["metric_uri"] == "dyn:RMSEMetric"

    def test_none_value_dropped(self):
        result = cw._derive_dqv_metrics({"RMSE_median": None, "CCC_median": 0.9})
        # Only CCC survives — None is treated as missing
        assert len(result) == 1
        assert result[0]["metric_uri"] == "dyn:CCCMetric"


# ============================================================================
# _build_optimizer_block
# ============================================================================

class TestBuildOptimizerBlock:

    def test_none_config_minimal_block(self):
        s = CalibrationState(method_uri=METHOD_PINN)
        result = cw._build_optimizer_block(s, "JCPINN")
        assert result == {"type": "JCPINN"}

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
            jc_optimizer="adam",
            jc_lr=1e-3,
        )
        s = CalibrationState(
            training_config=cfg,
            ensemble_enabled=True,
            ensemble_size=5,
        )
        result = cw._build_optimizer_block(s, "JCPINN")
        assert result["type"] == "JCPINNTrainer"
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
        result = cw._build_optimizer_block(s, "JCPINN")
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
            state=self._state(),
            activity_id="Act_X",
            card_id="Card_X",
            method_label="JCPINN",
            timestamp="2026-05-18T10:00:00",
            output_dir=tmp_path,
        )
        assert data["activity_id"] == "Act_X"
        assert data["method"] == "JCPINN"
        assert data["seed"] == 42
        assert data["material_uri"] == DYN_NS + "SS316"
        assert data["card_uri"] == "dyn:Card_X"
        assert data["timestamp"] == "2026-05-18T10:00:00"

    def test_empty_test_uris_skipped(self, tmp_path):
        data = cw._build_activity_data(
            state=self._state(),
            activity_id="A", card_id="C",
            method_label="JCPINN", timestamp="ts", output_dir=tmp_path,
        )
        assert data["test_uris"] == ["dyn:Test1", "dyn:Test2"]

    def test_bounds_uri_extracted(self, tmp_path):
        data = cw._build_activity_data(
            state=self._state(),
            activity_id="A", card_id="C",
            method_label="JCPINN", timestamp="ts", output_dir=tmp_path,
        )
        assert data["bounds_uri"] == "dyn:Level2Bounds"

    def test_no_dataset_zero_bounds_and_tests(self, tmp_path):
        s = CalibrationState(
            material_uri=DYN_NS + "SS316",
            method_uri=METHOD_PINN,
        )
        data = cw._build_activity_data(
            state=s,
            activity_id="A", card_id="C",
            method_label="JCPINN", timestamp="ts", output_dir=tmp_path,
        )
        assert data["test_uris"] == []
        assert data["bounds_uri"] == ""


# ============================================================================
# _build_card_data
# ============================================================================

class TestBuildCardData:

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
            state=s, activity_id="Act_X", card_id="Card_X",
        )
        assert data["card_id"] == "Card_X"
        assert data["material_uri"] == DYN_NS + "SS316"
        assert data["activity_uri"] == "dyn:Act_X"
        assert data["is_active"] is True
        assert data["jc_params"] == {"A": 350.0}
        assert data["standard_errors"] == {"A": 5.0}
        assert data["identifiability_flag_m"] == "weak"

    def test_dqv_metrics_derived_from_summary(self):
        # Assessment has no pre-shaped dqv_metrics — derived from summary
        s = CalibrationState(
            method_uri=METHOD_PINN,
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            assessment={"summary": {"RMSE_median": 12.5}},
        )
        data = cw._build_card_data(
            state=s, activity_id="A", card_id="C",
        )
        assert len(data["dqv_metrics"]) == 1
        assert data["dqv_metrics"][0]["metric_uri"] == "dyn:RMSEMetric"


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
