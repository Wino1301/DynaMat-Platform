"""Tests for dynamat.models.calibration.fit.io.writer.

``write_outputs`` is the Fit calibration driver — assembles the
shared-writer input dicts from the per-method FitResult /
UncertaintyResult / DiagnosticsResult / CalibrationDataset and
delegates the actual RDF + JSON emission to
:mod:`dynamat.models.calibration.io`.  Tests exercise both the
driver-level assembly and the private ``_build_analysis_files`` directly.

Validates that:
- ``write_outputs`` returns a dict with the documented keys
  (``activity_ttl`` / ``parameter_card_ttl`` / ``training_card_json``)
  and all three files actually land on disk under ``output_dir``.
- ``output_dir`` is created if missing.
- The activity TTL is typed as :class:`dyn:JCCalibrationActivity` with
  ``dyn:hasMethod dyn:SimplifiedFit``.
- The parameter card TTL is typed as :class:`dyn:JCParameterCard`
  and carries 5 JC parameter QV BNodes + DQV measurements +
  identifiability flag.
- The training card JSON carries the documented top-level keys
  (method, material_uri, tests, bounds, jc_params, etc.).
- ``fit_config=None`` skips the hyperparameter config BNode (no
  ``dyn:hasHyperparameterConfig`` triple on the activity).
- ``fit_config`` supplied → ``dyn:SimplifiedFitHyperparameterConfig``
  BNode appears on the activity.
- ``_build_analysis_files``: 3 reference dicts with documented keys
  (uri, label, path, vis_type).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rdflib import RDF, Graph, URIRef

from dynamat.models.calibration.fit.assessment.diagnostics import DiagnosticsResult
from dynamat.models.calibration.fit.io.writer import (
    _build_analysis_files,
    write_outputs,
)


# ============================================================================
# Synthetic fixtures
# ============================================================================

def _make_dataset(material_uri="dyn:A356", material_name="A356",
                  strain_range=(0.0, 0.3), strain_rate_range=(10.0, 5000.0),
                  T_star_range=(0.0, 0.5), n_tests=2):
    from dynamat.models.constitutive import ParameterBounds
    bounds = ParameterBounds(
        bounds={
            "A": (100.0, 500.0), "B": (50.0, 500.0), "n": (0.05, 1.0),
            "C": (0.001, 0.1), "m": (0.5, 2.0),
        },
        source_uri="dyn:Bounds_A356_L2", level=2,
    )
    tests = []
    for i in range(n_tests):
        eps = np.linspace(0.01, 0.30, 30)
        tests.append(SimpleNamespace(
            test_id=f"T{i+1}",
            specimen_id=f"S{i+1}",
            test_uri=f"dyn:T{i+1}",
            strain=eps,
            strain_rate=np.full_like(eps, 1000.0 * (i + 1)),
            T_star=np.full_like(eps, 0.05),
            stress=np.full_like(eps, 250.0),
            w_point=np.ones_like(eps),
            w_test=1.0,
            time=np.arange(30, dtype=float),
            # Mirrors TestData.assessment_mask: no science window and an
            # all-ones w_point resolve to every point.  The writer
            # reduces strain rate over this window, so a double that
            # omits it no longer stands in for a real TestData.
            assessment_mask=np.ones_like(eps, dtype=bool),
        ))
    ds = SimpleNamespace(
        material_uri=material_uri,
        material_name=material_name,
        tests=tests,
        jc_bounds=bounds,
        strain_range=strain_range,
        strain_rate_range=strain_rate_range,
        T_star_range=T_star_range,
    )
    return ds


def _make_fit_result():
    return SimpleNamespace(
        params={"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0},
        params_array=np.array([250.0, 100.0, 0.3, 0.014, 1.0]),
        jacobian=np.eye(5),
        residuals=np.zeros(5),
        cost=0.1,
        optimality=1e-9,
        nfev=42,
        njev=10,
        success=True,
        message="converged",
        n_tests=2,
        n_points=60,
        n_effective=48,
    )


def _make_uncertainty_result():
    return SimpleNamespace(
        standard_errors={"A": 5.0, "B": 2.0, "n": 0.01,
                         "C": 0.001, "m": 0.05},
        covariance_matrix=np.eye(5) * 0.01,
        correlation_matrix=np.eye(5),
        residual_variance=0.001,
        # Both flag carriers, matching the real UncertaintyResult:
        # the per-parameter dict (model-agnostic, and the only one a
        # Zerilli-Armstrong card gets) and the JC-scoped m alias.
        identifiability_flags={
            "A": "identified", "B": "identified", "n": "identified",
            "C": "poorly_identified", "m": "identified",
        },
        identifiability_flag_m="identified",
    )


def _make_diagnostics_result():
    # The real dataclass: a field added to it gets its default here.
    return DiagnosticsResult(
        per_test=[],
        summary={"RMSE_median": 1.5, "n_tests": 2},
        dqv_metrics=[
            {"metric_uri": "dyn:RMSEMetric", "value": 1.5},
            {"metric_uri": "dyn:CCCMetric", "value": 0.99},
        ],
    )


# The fit's activity and card name their creator; write_outputs raises
# without one (review finding H8). A placeholder URI: these tests read
# the output back, they do not validate it.
_CREATOR = "dyn:User_Test"


# ============================================================================
# write_outputs — top-level contract
# ============================================================================

class TestWriteOutputsTopLevel:

    def test_missing_creator_raises_before_writing(self, tmp_path, ontology_manager):
        target = tmp_path / "calib_out"
        with pytest.raises(ValueError, match="created_by"):
            write_outputs(
                _make_fit_result(), _make_uncertainty_result(),
                _make_diagnostics_result(), _make_dataset(),
                output_dir=target, ontology_manager=ontology_manager,
            )
        assert not target.exists()

    def test_activity_and_card_carry_creator_and_operator(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        dyn = "https://dynamat.utep.edu/ontology#"
        user = URIRef(dyn + "User_Test")
        act_g = Graph().parse(str(result["activity_ttl"]), format="turtle")
        card_g = Graph().parse(str(result["parameter_card_ttl"]), format="turtle")
        assert (None, URIRef(dyn + "hasUser"), user) in act_g
        assert (None, URIRef(dyn + "hasCreatedBy"), user) in act_g
        assert (None, URIRef(dyn + "hasCreatedBy"), user) in card_g
        assert (None, URIRef(dyn + "hasAppVersion"), None) in card_g
        assert (None, URIRef(dyn + "hasUser"), None) not in card_g

    def test_returns_three_documented_keys(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path / "calib_out",
            ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        assert set(result.keys()) == {
            "activity_ttl", "parameter_card_ttl", "training_card_json",
        }

    def test_all_three_files_on_disk(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path / "calib_out",
            ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        for path in result.values():
            assert path.exists()
            assert path.stat().st_size > 0

    def test_output_dir_created_when_missing(self, tmp_path, ontology_manager):
        target = tmp_path / "does_not_exist" / "nested"
        assert not target.exists()
        write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=target, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        assert target.is_dir()

    def test_paths_dict_carries_path_objects(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path / "calib_out",
            ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        for path in result.values():
            assert isinstance(path, Path)


# ============================================================================
# Activity TTL contents
# ============================================================================

class TestActivityTtlContents:

    def test_typed_as_calibration_activity(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        g = Graph()
        g.parse(str(result["activity_ttl"]), format="turtle")
        DYN = ontology_manager.namespace_manager.DYN
        activity = DYN["JCFit_A356"]
        assert (activity, RDF.type, DYN.JCCalibrationActivity) in g

    def test_method_is_simplified_fit(self, tmp_path, ontology_manager):
        # hasMethod takes the CalibrationMethod individual URI.
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        g = Graph()
        g.parse(str(result["activity_ttl"]), format="turtle")
        DYN = ontology_manager.namespace_manager.DYN
        activity = DYN["JCFit_A356"]
        methods = list(g.objects(activity, DYN.hasMethod))
        assert len(methods) == 1
        assert str(methods[0]) == str(DYN.SimplifiedFit)


# ============================================================================
# Parameter card TTL contents
# ============================================================================

class TestParameterCardTtlContents:

    def test_typed_as_parameter_card(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        g = Graph()
        g.parse(str(result["parameter_card_ttl"]), format="turtle")
        DYN = ontology_manager.namespace_manager.DYN
        card = DYN["JCCard_A356_fit"]
        assert (card, RDF.type, DYN.JCParameterCard) in g

    def test_for_material_link_emitted(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        g = Graph()
        g.parse(str(result["parameter_card_ttl"]), format="turtle")
        DYN = ontology_manager.namespace_manager.DYN
        card = DYN["JCCard_A356_fit"]
        mats = list(g.objects(card, DYN.forMaterial))
        assert len(mats) == 1
        assert str(mats[0]).endswith("A356")

    def test_identifiability_flag_emitted(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        g = Graph()
        g.parse(str(result["parameter_card_ttl"]), format="turtle")
        DYN = ontology_manager.namespace_manager.DYN
        card = DYN["JCCard_A356_fit"]
        flag = list(g.objects(card, DYN.hasIdentifiabilityFlag_M))[0]
        assert str(flag) == "identified"

    def test_dqv_measurements_emitted(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        g = Graph()
        g.parse(str(result["parameter_card_ttl"]), format="turtle")
        DYN = ontology_manager.namespace_manager.DYN
        DQV = ontology_manager.namespace_manager.DQV
        card = DYN["JCCard_A356_fit"]
        # 2 DQV metrics supplied in the diagnostics result.
        m = list(g.objects(card, DQV.hasQualityMeasurement))
        assert len(m) == 2


# ============================================================================
# Training card JSON contents
# ============================================================================

class TestValidationSet:
    """A held-out test: the activity names the set, the card scores it (H34)."""

    @staticmethod
    def _write(tmp_path, ontology_manager, config=None):
        dataset = _make_dataset(n_tests=3)
        dataset.validation_tests = [dataset.tests.pop()]
        # Full URIs, as CalibrationDataset.validation_files gives them.
        dataset.validation_files = lambda: {
            "https://dynamat.utep.edu/ontology#T3_processed_csv_33333333": "3" * 64,
        }
        diagnostics = _make_diagnostics_result()
        diagnostics.validation_summary = {"RMSE_median": 7.5, "CCC_median": 0.9, "n_tests": 1}
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(), diagnostics, dataset,
            output_dir=tmp_path, ontology_manager=ontology_manager,
            created_by=_CREATOR, config=config,
        )
        g = Graph()
        g.parse(str(result["activity_ttl"]), format="turtle")
        g.parse(str(result["parameter_card_ttl"]), format="turtle")
        return g, ontology_manager.namespace_manager.DYN

    def test_the_activity_names_the_held_out_test(self, tmp_path, ontology_manager):
        g, DYN = self._write(tmp_path, ontology_manager)
        PROV = URIRef("http://www.w3.org/ns/prov#hadMember")
        held = DYN["JCFit_A356_ValidationSet"]
        assert (held, RDF.type, DYN.ValidationSet) in g
        assert list(g.objects(held, PROV)) == [DYN["T3"]]

    def test_the_set_names_the_file_it_was_scored_on(self, tmp_path, ontology_manager):
        from dynamat.ontology.payload_checksum import read_scored_files
        g, DYN = self._write(tmp_path, ontology_manager)
        assert read_scored_files(g, DYN["JCFit_A356_ValidationSet"]) == {
            str(DYN["T3_processed_csv_33333333"]): "3" * 64,
        }
        # Not one of the run's inputs.
        used = {str(o) for o in g.objects(None, URIRef("http://www.w3.org/ns/prov#used"))}
        assert str(DYN["T3_processed_csv_33333333"]) not in used

    def test_the_dataset_wins_over_the_callers_config(self, tmp_path, ontology_manager):
        g, DYN = self._write(
            tmp_path, ontology_manager, config={"validation_test_uris": ["dyn:T1"]},
        )
        PROV = URIRef("http://www.w3.org/ns/prov#hadMember")
        assert list(g.objects(DYN["JCFit_A356_ValidationSet"], PROV)) == [DYN["T3"]]

    def test_the_card_scores_it_on_the_set(self, tmp_path, ontology_manager):
        g, DYN = self._write(tmp_path, ontology_manager)
        DQV = "http://www.w3.org/ns/dqv#"
        card = DYN["JCCard_A356_fit"]
        on_set = {
            str(g.value(m, URIRef(f"{DQV}isMeasurementOf"))).rsplit("#", 1)[-1]:
                float(g.value(m, URIRef(f"{DQV}value")))
            for m in g.objects(card, URIRef(f"{DQV}hasQualityMeasurement"))
            if g.value(m, URIRef(f"{DQV}computedOn")) == DYN["JCFit_A356_ValidationSet"]
        }
        assert on_set == {"RMSEMetric": 7.5, "CCCMetric": 0.9}

    def test_the_fit_values_stay_as_they_were(self, tmp_path, ontology_manager):
        g, DYN = self._write(tmp_path, ontology_manager)
        DQV = "http://www.w3.org/ns/dqv#"
        plain = [m for m in g.objects(DYN["JCCard_A356_fit"], URIRef(f"{DQV}hasQualityMeasurement"))
                 if g.value(m, URIRef(f"{DQV}computedOn")) is None]
        assert len(plain) == 2


class TestTrainingCardJsonContents:

    def test_top_level_keys_present(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        loaded = json.loads(result["training_card_json"].read_text())
        for key in (
            "method", "material_uri", "material_name", "tests", "bounds",
            "bounds_source", "bounds_level", "optimizer", "jc_params",
            "standard_errors", "covariance_matrix", "correlation_matrix",
            "residual_variance", "identifiability_flag_m", "timestamp",
            "n_tests", "n_points", "n_effective", "generator",
            "assessment_summary",
        ):
            assert key in loaded

    def test_n_effective_persisted_as_the_se_observation_count(self, tmp_path,
                                                               ontology_manager):
        # The in-window count is the denominator behind the standard
        # errors, so the run artifact has to record it alongside n_points.
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        loaded = json.loads(result["training_card_json"].read_text())
        assert loaded["n_points"] == 60
        assert loaded["n_effective"] == 48

    def test_method_is_simplified_fit(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        loaded = json.loads(result["training_card_json"].read_text())
        assert loaded["method"] == "SimplifiedFit"

    def test_optimizer_block_carries_scipy_metadata(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        loaded = json.loads(result["training_card_json"].read_text())
        opt = loaded["optimizer"]
        assert opt["type"] == "scipy.optimize.least_squares"
        assert opt["nfev"] == 42
        assert opt["success"] is True

    def test_bounds_dict_has_five_params(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        loaded = json.loads(result["training_card_json"].read_text())
        assert set(loaded["bounds"].keys()) == {"A", "B", "n", "C", "m"}

    def test_tests_block_carries_per_test_metadata(self, tmp_path, ontology_manager):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(n_tests=3),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        loaded = json.loads(result["training_card_json"].read_text())
        assert len(loaded["tests"]) == 3
        first = loaded["tests"][0]
        for key in ("test_id", "specimen_id", "n_points", "strain_rate_mean"):
            assert key in first

    def test_strain_rate_mean_is_reduced_over_the_assessment_window(
        self, tmp_path, ontology_manager,
    ):
        """Regression: the rate was averaged over the whole record.

        The double's rate is a flat 1000/2000/3000 per test inside an
        all-points window, so the reported value must equal it exactly.
        Averaging unmasked (the old behaviour) folds in every point
        outside the loading window, where the rate is ~0, and understated
        real SS316 tests by 1.7-2.7x.  Asserting the *value* — key
        presence alone let a silent 0.0 through.
        """
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(n_tests=3),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        loaded = json.loads(result["training_card_json"].read_text())
        rates = [t["strain_rate_mean"] for t in loaded["tests"]]
        assert rates == pytest.approx([1000.0, 2000.0, 3000.0])

    def test_edot_ref_defaults_to_one_when_dataset_lacks_it(
        self, tmp_path, ontology_manager,
    ):
        # SimpleNamespace dataset without edot_ref -> quasi-static 1.0.
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        loaded = json.loads(result["training_card_json"].read_text())
        assert loaded["edot_ref"] == pytest.approx(1.0)

    def test_edot_ref_propagates_to_json_and_card_ttl(
        self, tmp_path, ontology_manager,
    ):
        # Dynamic-convention dataset: edot_ref lands in the JSON card
        # AND as a dyn:hasReferenceStrainRate QV on the card TTL.
        ds = _make_dataset()
        ds.edot_ref = 2000.0
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), ds,
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
        )
        loaded = json.loads(result["training_card_json"].read_text())
        assert loaded["edot_ref"] == pytest.approx(2000.0)

        g = Graph()
        g.parse(str(result["parameter_card_ttl"]), format="turtle")
        ns = ontology_manager.namespace_manager
        DYN, QUDT = ns.DYN, ns.QUDT
        card = DYN["JCCard_A356_fit"]
        qvs = list(g.objects(card, DYN.hasReferenceStrainRate))
        assert len(qvs) == 1
        value = list(g.objects(qvs[0], QUDT.numericValue))[0]
        assert float(value) == pytest.approx(2000.0)


# ============================================================================
# fit_config dispatch
# ============================================================================

class TestFitConfigDispatch:

    def test_fit_config_none_skips_hyperparameter_block(
        self, tmp_path, ontology_manager,
    ):
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
            fit_config=None,
        )
        g = Graph()
        g.parse(str(result["activity_ttl"]), format="turtle")
        DYN = ontology_manager.namespace_manager.DYN
        activity = DYN["JCFit_A356"]
        hp = list(g.objects(activity, DYN.hasHyperparameterConfig))
        assert hp == []

    def test_fit_config_supplied_emits_hyperparameter_block(
        self, tmp_path, ontology_manager,
    ):
        from dynamat.models.calibration.fit.core.fit import JCFitConfig
        result = write_outputs(
            _make_fit_result(), _make_uncertainty_result(),
            _make_diagnostics_result(), _make_dataset(),
            output_dir=tmp_path, ontology_manager=ontology_manager, created_by=_CREATOR,
            fit_config=JCFitConfig(),
        )
        g = Graph()
        g.parse(str(result["activity_ttl"]), format="turtle")
        DYN = ontology_manager.namespace_manager.DYN
        activity = DYN["JCFit_A356"]
        hp = list(g.objects(activity, DYN.hasHyperparameterConfig))
        assert len(hp) == 1


# ============================================================================
# _build_analysis_files
# ============================================================================

class TestBuildAnalysisFiles:

    def test_three_files_returned(self, tmp_path):
        result = _build_analysis_files("Act_X", tmp_path)
        assert len(result) == 3

    def test_each_dict_has_documented_keys(self, tmp_path):
        result = _build_analysis_files("Act_X", tmp_path)
        for d in result:
            assert set(d.keys()) == {"uri", "label", "path", "vis_type"}

    def test_activity_id_propagates_to_uris(self, tmp_path):
        result = _build_analysis_files("Act_X", tmp_path)
        uris = [d["uri"] for d in result]
        assert all(uri.startswith("Act_X_") for uri in uris)

    def test_paths_under_output_dir(self, tmp_path):
        result = _build_analysis_files("Act_X", tmp_path)
        for d in result:
            assert Path(d["path"]).parent == tmp_path

    def test_filenames_documented(self, tmp_path):
        result = _build_analysis_files("Act_X", tmp_path)
        names = {Path(d["path"]).name for d in result}
        assert names == {
            "calibration_activity.ttl",
            "parameter_card.ttl",
            "training_card.json",
        }
