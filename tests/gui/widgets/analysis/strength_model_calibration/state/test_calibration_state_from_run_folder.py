"""Tests for CalibrationState.from_run_folder reconstruction factory.

Validates that:
- Single-seed happy path round-trips material_uri, method_uri,
  hyperparameter form data, calibration config form data,
  quality criteria, training_config, training_result, assessment,
  uncertainty, output_dir.
- Ensemble happy path builds an EnsembleResult with the correct
  number of seed_results and reads consensus_params + IQR from
  the ensemble parameter card.
- Missing activity TTL raises FileNotFoundError with the dir contents.
- Activity TTL without hasCalibrationConfig BNode leaves the
  calibration_config_form_data field at None (documented behaviour).
- Missing checkpoint_final.pt on the PINN single-seed path raises
  FileNotFoundError.
- A reloaded run holds the tests it recorded, whatever else passes its
  gates today; an ensemble that recorded no selection reads its members'.
- A reloaded PINN run (and each ensemble member, which is what a merge
  takes its consensus over) holds the network, parameters and sigmoid
  values of the checkpoint its card was exported from, and the training
  record of ``checkpoint_final.pt``.
- A reloaded run's summary states the card's quality values and surface
  profile, not the assessment CSV's: a data pass can re-score the card
  without rewriting the CSV, and a re-save writes the summary back.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rdflib import BNode, Graph, Literal, OWL, RDF, RDFS, URIRef
from rdflib.namespace import XSD

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    DYN_NS,
    METHOD_PINN,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
    ensemble_member_dirs,
    network_checkpoint,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)

from dynamat.ontology.payload_checksum import RunInputCheck, write_used_files

PROV = "http://www.w3.org/ns/prov#"
QUDT = "http://qudt.org/schema/qudt/"
DQV = "http://www.w3.org/ns/dqv#"


# ===========================================================================
# Fake OntologyManager + run-folder fixtures
# ===========================================================================

@pytest.fixture
def fake_ontology_manager(monkeypatch):
    """Light-weight OntologyManager double + stub CalibrationExperimentLoader.

    The loader call would otherwise touch the real ontology + user_data;
    we stub it to return a SimpleNamespace dataset object so the
    from_run_folder factory completes without I/O outside the tmp
    run folder. The graph attribute is populated with a single
    rdfs:label triple so _resolve_material_label resolves the
    material name we care about.
    """
    g = Graph()
    material_uri = URIRef(f"{DYN_NS}A356")
    g.add((material_uri, RDFS.label, Literal("A356", lang="en")))
    fake_om = SimpleNamespace(graph=g)

    fake_dataset = SimpleNamespace(
        material_name="A356",
        tests=[],
        jc_bounds=SimpleNamespace(
            A=(100.0, 500.0), B=(100.0, 500.0),
            n=(0.1, 1.0), C=(0.001, 0.1), m=(0.5, 1.5),
        ),
    )

    class FakeLoader:
        def __init__(self, om):
            self.om = om

        def load(self, material_uri, **kwargs):
            return fake_dataset

    monkeypatch.setattr(
        "dynamat.ontology.query.calibration_experiment_loader.CalibrationExperimentLoader",
        FakeLoader,
    )
    return fake_om


def _write_minimal_checkpoint(checkpoint_path):
    """Write a minimal SeparableNetwork + ParameterLayer checkpoint."""
    pytest.importorskip("torch")
    import torch
    from dynamat.models.calibration.pinn.core.parameter_layer import ParameterLayer
    from dynamat.models.calibration.pinn.core.network import SeparableNetwork

    network = SeparableNetwork(
        branch_dims=(8, 8), coupling_dims=(8, 8),
        activation="silu", output_activation="softplus",
    )
    network.set_normalization((0.0, 1.0), (1.0, 10.0), (0.0, 1.0))
    bounds = {
        "A": (100.0, 500.0), "B": (100.0, 500.0),
        "n": (0.1, 1.0), "C": (0.001, 0.1), "m": (0.5, 1.5),
    }
    parameter_layer = ParameterLayer(bounds, edot_ref=1.0)

    torch.save({
        "network_state": network.state_dict(),
        "jc_layer_state": parameter_layer.state_dict(),
        "branch_dims": (8, 8),
        "coupling_dims": (8, 8),
        "activation": "silu",
        "output_activation": "softplus",
        "edot_ref": 1.0,
        "jc_params": {"A": 350.0, "B": 275.0, "n": 0.36, "C": 0.022, "m": 1.0},
        "sigmoid_values": {"A": 0.5, "B": 0.5, "n": 0.5, "C": 0.5, "m": 0.5},
        "epoch": 1500,
        "converged": True,
        "convergence_epoch": 1200,
        "best_data_loss": 0.001,
        "best_phys_loss": 0.005,
        "tag": "final",
    }, checkpoint_path)



def _build_single_seed_activity_ttl(path, *, run_name, material_uri, with_calib_config=True):
    """Hand-write a minimal single-seed activity TTL."""
    g = Graph()
    g.bind("dyn", DYN_NS)
    g.bind("prov", PROV)

    activity = URIRef(f"{DYN_NS}{run_name}_CalibActivity")
    g.add((activity, RDF.type, URIRef(DYN_NS + 'JCCalibrationActivity')))
    g.add((activity, RDF.type, OWL.NamedIndividual))
    g.add((activity, URIRef(DYN_NS + 'hasMethod'), URIRef(DYN_NS + 'PINN')))
    g.add((activity, URIRef(PROV + "startedAtTime"),
           Literal("2026-05-15T10:00:00", datatype=XSD.dateTime)))

    if with_calib_config:
        cfg = BNode()
        g.add((activity, URIRef(DYN_NS + 'hasCalibrationConfig'), cfg))
        g.add((cfg, RDF.type, URIRef(DYN_NS + 'CalibrationConfig')))
        # Forward eval points (the one CFG property the writer round-trips today)
        g.add((cfg, URIRef(DYN_NS + 'hasForwardEvalPoints'),
               Literal(50, datatype=XSD.integer)))
        # Export snapshot — the stage the run's derived artefacts describe
        g.add((cfg, URIRef(DYN_NS + 'hasExportSnapshot'),
               Literal("best_clean", datatype=XSD.string)))
        # Surface slice temperature the OOD CSVs were regenerated at
        g.add((cfg, URIRef(DYN_NS + 'hasSurfaceTstarRef'),
               Literal(0.04, datatype=XSD.double)))
        # Quality measurement criterion
        crit = BNode()
        g.add((cfg, URIRef(DYN_NS + 'hasMeasurementCriterion'), crit))
        g.add((crit, URIRef(DYN_NS + 'hasMetric'),
               URIRef(DYN_NS + 'Metric_FBC_Plateau')))
        g.add((crit, URIRef(DYN_NS + "hasOperator"),
               Literal(">=", datatype=XSD.string)))
        g.add((crit, URIRef(DYN_NS + 'hasThreshold'),
               Literal(0.80, datatype=XSD.double)))

    # Hyperparameter config BNode (PINN)
    hp = BNode()
    g.add((activity, URIRef(DYN_NS + 'hasHyperparameterConfig'), hp))
    g.add((hp, RDF.type, URIRef(DYN_NS + 'PINNHyperparameterConfig')))
    g.add((hp, URIRef(DYN_NS + 'hasLearningRate'),
           Literal(0.001, datatype=XSD.double)))
    g.add((hp, URIRef(DYN_NS + 'hasMaxEpochs'),
           Literal(2000, datatype=XSD.integer)))
    g.add((hp, URIRef(DYN_NS + 'hasBranchDims'),
           Literal("16,16", datatype=XSD.string)))
    g.add((hp, URIRef(DYN_NS + 'hasSeed'),
           Literal(42, datatype=XSD.integer)))

    g.serialize(destination=str(path), format="turtle")


def _build_single_seed_card_ttl(path, *, run_name, material_uri):
    """Hand-write a minimal single-seed parameter card TTL."""
    g = Graph()
    g.bind("dyn", DYN_NS)
    g.bind("qudt", QUDT)

    card = URIRef(DYN_NS + run_name + '_CalibCard')
    g.add((card, RDF.type, URIRef(DYN_NS + 'JCParameterCard')))
    g.add((card, RDF.type, OWL.NamedIndividual))
    g.add((card, URIRef(DYN_NS + 'forMaterial'), URIRef(material_uri)))
    g.add((card, URIRef(DYN_NS + 'isActive'),
           Literal(True, datatype=XSD.boolean)))
    g.add((card, URIRef(DYN_NS + 'hasSeed'),
           Literal(42, datatype=XSD.integer)))

    # JC param QV BNodes
    jc_props = [
        ('hasJCYieldStrength', 350.0),
        ('hasHardeningConstant', 275.0),
        ('hasJCHardeningExponent', 0.36),
        ('hasStrainRateCoefficient', 0.022),
        ('hasThermalSofteningCoefficient', 1.0),
    ]
    for prop_local, val in jc_props:
        qv = BNode()
        g.add((card, URIRef(DYN_NS + prop_local), qv))
        g.add((qv, RDF.type, URIRef(QUDT + 'QuantityValue')))
        g.add((qv, URIRef(QUDT + 'numericValue'),
               Literal(val, datatype=XSD.double)))
        g.add((qv, URIRef(QUDT + 'standardUncertainty'),
               Literal(val * 0.05, datatype=XSD.double)))

    g.serialize(destination=str(path), format="turtle")


def _build_training_card_json(path):
    """Hand-write a minimal training_card.json."""
    data = {
        "method": "PINN",
        "material_name": "A356",
        "seed": 42,
        "jc_params": {"A": 350.0, "B": 275.0, "n": 0.36, "C": 0.022, "m": 1.0},
        "standard_errors": {"A": 17.5, "B": 13.75, "n": 0.018, "C": 0.0011, "m": 0.05},
        "covariance_matrix": [[1.0, 0.1], [0.1, 1.0]],
        "correlation_matrix": [[1.0, 0.0], [0.0, 1.0]],
        "residual_variance": 0.001,
        "identifiability_flag_m": "OK",
    }
    path.write_text(json.dumps(data))


def _build_assessment_csvs(assessment_dir):
    """Hand-write minimal per_test_metrics.csv + material_summary.csv."""
    assessment_dir.mkdir(parents=True, exist_ok=True)
    per_test = assessment_dir / 'per_test_metrics.csv'
    with per_test.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['test_id', 'specimen_id', 'n_points', 'RMSE', 'CCC'])
        writer.writerow(['T001', 'S001', 100, 5.5, 0.92])
        writer.writerow(['T002', 'S002', 110, 6.1, 0.89])
    summary = assessment_dir / 'material_summary.csv'
    with summary.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['RMSE_median', 'RMSE_iqr', 'CCC_median', 'n_tests'])
        writer.writerow([5.8, 0.6, 0.905, 2])


@pytest.fixture
def single_seed_run_folder(tmp_path):
    """Build a minimal single-seed run folder under tmp_path."""
    material_root = tmp_path / "A356"
    single_seed_root = material_root / 'single_seed'
    run_name = "PINN_A356_001"
    run_dir = single_seed_root / run_name
    run_dir.mkdir(parents=True)

    material_uri = f'{DYN_NS}A356'
    _build_single_seed_activity_ttl(
        run_dir / f"{run_name}_calibration_activity.ttl",
        run_name=run_name, material_uri=material_uri,
    )
    _build_single_seed_card_ttl(
        run_dir / f"{run_name}_parameter_card.ttl",
        run_name=run_name, material_uri=material_uri,
    )
    _build_training_card_json(run_dir / 'training_card.json')
    _build_assessment_csvs(run_dir / 'assessment')

    # Minimal checkpoint (requires torch)
    _write_minimal_checkpoint(run_dir / 'checkpoint_final.pt')

    return run_dir


# ===========================================================================
# Single-seed happy path
# ===========================================================================

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@pytest.mark.skipif(not _HAS_TORCH, reason="torch required for single-seed reconstruction")
class TestSingleSeedHappyPath:
    """Verifies every field listed in CalibrationState.from_run_folder docstring round-trips."""

    def test_material_uri_roundtrip(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.material_uri == f'{DYN_NS}A356'

    def test_material_name_resolved_from_label(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.material_name == "A356"

    def test_method_uri_is_pinn(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.method_uri == METHOD_PINN

    def test_calibration_config_form_data(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.calibration_config_form_data is not None
        assert state.calibration_config_form_data[
            f'{DYN_NS}hasForwardEvalPoints'
        ] == 50

    def test_export_snapshot_restored(self, single_seed_run_folder, fake_ontology_manager):
        """dyn:hasExportSnapshot round-trips into the config form data,
        so the Export page's snapshot selector reopens on the stage
        the loaded run's artefacts actually describe."""
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.calibration_config_form_data[
            f'{DYN_NS}hasExportSnapshot'
        ] == "best_clean"

    def test_surface_tstar_ref_restored(self, single_seed_run_folder, fake_ontology_manager):
        """dyn:hasSurfaceTstarRef round-trips into the config form data,
        so the OOD page's T*_ref spin reopens on the temperature the
        run's surface CSVs were actually sliced at."""
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.calibration_config_form_data[
            f'{DYN_NS}hasSurfaceTstarRef'
        ] == 0.04

    def test_quality_measurement_criteria(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.quality_measurement_criteria == {
            f'{DYN_NS}Metric_FBC_Plateau': ('>=', 0.80),
        }

    def test_pinn_form_data_populated(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.pinn_form_data is not None
        assert state.simplified_form_data is None
        assert state.pinn_form_data[f'{DYN_NS}hasLearningRate'] == pytest.approx(0.001)
        assert state.pinn_form_data[f'{DYN_NS}hasMaxEpochs'] == 2000
        assert state.pinn_form_data[f'{DYN_NS}hasSeed'] == 42

    def test_output_dir_is_run_folder(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.output_dir == single_seed_run_folder

    def test_dataset_populated(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.dataset is not None  # stubbed by fake_ontology_manager
        assert state.dataset.material_name == "A356"

    def test_training_config_pinn(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        assert isinstance(state.training_config, TrainingConfig)
        assert state.training_config.lr_initial == pytest.approx(0.001)
        assert state.training_config.max_epochs == 2000
        assert state.training_config.branch_dims == (16, 16)
        assert state.training_config.seed == 42

    def test_training_result_has_jc_params(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.training_result is not None
        assert state.training_result.jc_params["A"] == pytest.approx(350.0)
        assert state.training_result.jc_params["B"] == pytest.approx(275.0)
        assert state.training_result.final_epoch == 1500
        assert state.training_result.converged is True

    def test_assessment_loaded(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.assessment is not None
        assert len(state.assessment["per_test"]) == 2
        assert state.assessment["summary"]["n_tests"] == 2
        assert state.assessment["per_test_arrays"] == {}

    def test_uncertainty_from_json(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.uncertainty is not None
        assert state.uncertainty["standard_errors"]["A"] == pytest.approx(17.5)
        assert state.uncertainty["identifiability_flag_m"] == "OK"
        import numpy as np
        assert isinstance(state.uncertainty["covariance_matrix"], np.ndarray)

    def test_input_files_compared_with_the_recorded(
        self, single_seed_run_folder, fake_ontology_manager, monkeypatch, caplog,
    ):
        """A run compares what it read with what is on disk; one without checksums still loads."""
        state = CalibrationState.from_run_folder(single_seed_run_folder, fake_ontology_manager)
        assert state.input_check == RunInputCheck()
        assert not [r for r in caplog.records if "input files" in r.getMessage()]

        path = single_seed_run_folder / "PINN_A356_001_calibration_activity.ttl"
        graph = Graph().parse(path, format="turtle")
        files = {f"{DYN_NS}DYNML_A356_000{i}_SHPBTest_processed_csv": str(i) * 64 for i in (1, 2)}
        write_used_files(graph, URIRef(f"{DYN_NS}PINN_A356_001_CalibActivity"), files)
        graph.serialize(destination=str(path), format="turtle")
        now = dict(files)
        now[f"{DYN_NS}DYNML_A356_0002_SHPBTest_processed_csv"] = "f" * 64
        dataset = CalibrationState.from_run_folder(single_seed_run_folder, fake_ontology_manager).dataset
        dataset.used_files = lambda: now

        state = CalibrationState.from_run_folder(single_seed_run_folder, fake_ontology_manager)
        assert state.input_check.changed == (f"{DYN_NS}DYNML_A356_0002_SHPBTest_processed_csv",)
        assert state.training_result is not None
        assert "1 of 2 input files changed since the saved run: DYNML_A356_0002" in caplog.text

    def test_cards_compared_with_the_recorded(
        self, single_seed_run_folder, fake_ontology_manager, caplog,
    ):
        """The bounds cards it searched in and the card it started from, as they are now.

        A derivation folder's card is found beside the run's material folder,
        a catalog card in the ontology graph, the parent in its run folder.
        """
        from dynamat.ontology.card_digest import card_value_digest
        from dynamat.ontology.payload_checksum import write_derivation, write_used_values

        run_dir = single_seed_run_folder
        material_root = run_dir.parent.parent
        folder_card, catalog_card = f"{DYN_NS}A356_JCBounds_001", f"{DYN_NS}MetalJCBounds"
        parent = f"{DYN_NS}PINN_A356_000_CalibCard"

        def bounds_card(upper):
            path = material_root / "bounds" / "JCBOUNDS_A356_001" / "A356_JCBounds_001_bounds_card.ttl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
                "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
                "dyn:A356_JCBounds_001 a dyn:JCParameterBounds ;\n"
                "    dyn:hasJCYieldStrength [ a dyn:BoundsQuantityValue ;\n"
                f"        qudt:lowerBound 1e+02 ; qudt:upperBound {upper} ] ;\n"
                "    dyn:hasTargetMaterial dyn:A356 .\n", encoding="utf-8")
            return Graph().parse(path, format="turtle")

        catalog = fake_ontology_manager.graph
        qv = BNode()
        catalog.add((URIRef(catalog_card), URIRef(DYN_NS + "hasJCYieldStrength"), qv))
        catalog.add((qv, URIRef(QUDT + "lowerBound"), Literal(50.0)))
        catalog.add((qv, URIRef(QUDT + "upperBound"), Literal(900.0)))
        parent_dir = material_root / "single_seed" / "PINN_A356_000"
        parent_dir.mkdir()
        parent_path = parent_dir / "PINN_A356_000_parameter_card.ttl"
        _build_single_seed_card_ttl(parent_path, run_name="PINN_A356_000",
                                    material_uri=f"{DYN_NS}A356")

        read = {
            folder_card: card_value_digest(bounds_card(5e+02), folder_card),
            catalog_card: card_value_digest(catalog, catalog_card),
            parent: card_value_digest(Graph().parse(parent_path, format="turtle"), parent),
        }
        activity = run_dir / "PINN_A356_001_calibration_activity.ttl"
        graph = Graph().parse(activity, format="turtle")
        write_used_values(graph, URIRef(f"{DYN_NS}PINN_A356_001_CalibActivity"),
                          {uri: read[uri] for uri in (folder_card, catalog_card)})
        graph.serialize(destination=str(activity), format="turtle")
        card = run_dir / "PINN_A356_001_parameter_card.ttl"
        graph = Graph().parse(card, format="turtle")
        write_derivation(graph, URIRef(f"{DYN_NS}PINN_A356_001_CalibCard"), parent, read[parent])
        graph.serialize(destination=str(card), format="turtle")

        check = CalibrationState.from_run_folder(run_dir, fake_ontology_manager).input_check
        assert (check.cards, check.cards_changed, check.cards_missing) == (3, (), ())
        assert check.summary().endswith("its 3 cards hold the values it read")
        assert "cards" not in caplog.text

        bounds_card(6e+02)        # a corridor edited since the run
        parent_path.unlink()      # the parent run deleted
        check = CalibrationState.from_run_folder(run_dir, fake_ontology_manager).input_check
        assert check.cards_changed == (folder_card,)
        assert check.cards_missing == (parent,)
        assert not check.ok
        assert ("1 of 3 cards hold other values than the saved run read: A356_JCBounds_001; "
                "1 of 3 cards not found now: PINN_A356_000_CalibCard") in caplog.text

    def test_not_ensemble(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.ensemble_enabled is False
        assert state.is_ensemble() is False

    def test_page_graphs_empty(self, single_seed_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        assert state.page_graphs == {}


# ===========================================================================
# Missing-file paths
# ===========================================================================

class TestMissingFiles:

    def test_missing_run_dir_raises(self, fake_ontology_manager, tmp_path):
        missing = tmp_path / "nonexistent"
        with pytest.raises(FileNotFoundError, match="nonexistent"):
            CalibrationState.from_run_folder(missing, fake_ontology_manager)

    def test_missing_activity_ttl_raises(self, fake_ontology_manager, tmp_path):
        empty_dir = tmp_path / "empty_run"
        empty_dir.mkdir()
        (empty_dir / "stray.txt").touch()
        with pytest.raises(FileNotFoundError, match="No activity TTL"):
            CalibrationState.from_run_folder(empty_dir, fake_ontology_manager)

    @pytest.mark.skipif(not _HAS_TORCH, reason="torch required")
    def test_missing_checkpoint_raises(self, single_seed_run_folder, fake_ontology_manager):
        ckpt = single_seed_run_folder / "checkpoint_final.pt"
        ckpt.unlink()
        with pytest.raises(FileNotFoundError, match="checkpoint_final.pt"):
            CalibrationState.from_run_folder(
                single_seed_run_folder, fake_ontology_manager,
            )


# ===========================================================================
# Documented behaviour: missing hasCalibrationConfig BNode
# ===========================================================================

@pytest.mark.skipif(not _HAS_TORCH, reason="torch required")
class TestMissingCalibConfig:
    """Activity TTL without hasCalibrationConfig leaves form_data at None."""

    def test_no_calib_config_leaves_form_data_none(
        self, fake_ontology_manager, tmp_path,
    ):
        material_root = tmp_path / "A356"
        run_dir = material_root / "single_seed" / "PINN_A356_001"
        run_dir.mkdir(parents=True)

        material_uri = f"{DYN_NS}A356"
        _build_single_seed_activity_ttl(
            run_dir / "PINN_A356_001_calibration_activity.ttl",
            run_name="PINN_A356_001", material_uri=material_uri,
            with_calib_config=False,
        )
        _build_single_seed_card_ttl(
            run_dir / "PINN_A356_001_parameter_card.ttl",
            run_name="PINN_A356_001", material_uri=material_uri,
        )
        _build_training_card_json(run_dir / "training_card.json")
        _write_minimal_checkpoint(run_dir / "checkpoint_final.pt")

        state = CalibrationState.from_run_folder(run_dir, fake_ontology_manager)
        assert state.calibration_config_form_data is None
        assert state.quality_measurement_criteria is None
        # Hyperparameter BNode is still present, so the form data lives:
        assert state.pinn_form_data is not None


# ===========================================================================
# Ensemble happy path
# ===========================================================================

def _build_ensemble_activity_ttl(path, *, run_name, ensemble_size, seed_activities):
    """Hand-write a minimal ensemble activity TTL."""
    g = Graph()
    g.bind("dyn", DYN_NS)
    g.bind("prov", PROV)

    activity = URIRef(f"{DYN_NS}{run_name}_CalibActivity")
    g.add((activity, RDF.type, URIRef(DYN_NS + "EnsembleCalibrationActivity")))
    g.add((activity, RDF.type, OWL.NamedIndividual))
    g.add((activity, URIRef(DYN_NS + "hasEnsembleSize"),
           Literal(ensemble_size, datatype=XSD.integer)))
    g.add((activity, URIRef(PROV + "startedAtTime"),
           Literal("2026-05-15T10:00:00", datatype=XSD.dateTime)))
    for seed_activity_uri in seed_activities:
        g.add((activity, URIRef(PROV + "wasInformedBy"),
               URIRef(seed_activity_uri)))

    g.serialize(destination=str(path), format="turtle")


def _build_ensemble_card_ttl(path, *, run_name, material_uri, seed_card_uris):
    """Hand-write a minimal ensemble parameter card TTL."""
    g = Graph()
    g.bind("dyn", DYN_NS)
    g.bind("prov", PROV)
    g.bind("qudt", QUDT)
    g.bind("dqv", DQV)

    card = URIRef(f"{DYN_NS}{run_name}_CalibCard")
    g.add((card, RDF.type, URIRef(DYN_NS + "EnsembleParameterCard")))
    g.add((card, RDF.type, OWL.NamedIndividual))
    g.add((card, URIRef(DYN_NS + "forMaterial"), URIRef(material_uri)))
    g.add((card, URIRef(DYN_NS + "isActive"),
           Literal(True, datatype=XSD.boolean)))
    for seed_card in seed_card_uris:
        g.add((card, URIRef(PROV + "hadMember"), URIRef(seed_card)))

    jc_props = [
        ("hasJCYieldStrength", 350.0, 5.0),
        ("hasHardeningConstant", 275.0, 4.0),
        ("hasJCHardeningExponent", 0.36, 0.01),
        ("hasStrainRateCoefficient", 0.022, 0.001),
        ("hasThermalSofteningCoefficient", 1.0, 0.02),
    ]
    for prop_local, val, iqr_val in jc_props:
        qv = BNode()
        g.add((card, URIRef(DYN_NS + prop_local), qv))
        g.add((qv, RDF.type, URIRef(QUDT + "QuantityValue")))
        g.add((qv, URIRef(QUDT + "numericValue"),
               Literal(val, datatype=XSD.double)))
        g.add((qv, URIRef(QUDT + "standardUncertainty"),
               Literal(val * 0.05, datatype=XSD.double)))
        g.add((qv, URIRef(DYN_NS + "hasEnsembleIQR"),
               Literal(iqr_val, datatype=XSD.double)))

    # Metric local names must match the dqv:Metric individuals the
    # runner emits (ENSEMBLE_DQV_METRIC_URIS, declared in
    # jc_calibration_individuals.ttl).  Kept as literals deliberately:
    # they pin the on-disk contract, so renaming the individuals
    # breaks this fixture loudly instead of silently.
    for metric_local, value in (
        ("ParamSpreadMetric", 0.05),
        ("SurfaceUncertaintyMetric", 12.0),
        ("AdequacyConcordanceMetric", 0.80),
    ):
        meas = BNode()
        g.add((card, URIRef(DQV + "hasQualityMeasurement"), meas))
        g.add((meas, URIRef(DQV + "isMeasurementOf"),
               URIRef(DYN_NS + metric_local)))
        g.add((meas, URIRef(DQV + "value"),
               Literal(value, datatype=XSD.double)))

    g.serialize(destination=str(path), format="turtle")


@pytest.fixture
def ensemble_run_folder(tmp_path):
    """Build a minimal ensemble run folder with 3 seeds under tmp_path."""
    material_root = tmp_path / "A356"
    single_seed_root = material_root / "single_seed"
    ensemble_root = material_root / "ensemble"
    ensemble_run_name = "PINN_A356_Ensemble_001"
    ensemble_dir = ensemble_root / ensemble_run_name
    ensemble_dir.mkdir(parents=True)

    material_uri = f"{DYN_NS}A356"
    seed_card_uris = []
    seed_activity_uris = []
    seed_run_names = [
        "PINN_A356_002", "PINN_A356_003", "PINN_A356_004",
    ]
    for seed_name in seed_run_names:
        seed_dir = single_seed_root / seed_name
        seed_dir.mkdir(parents=True)
        _build_single_seed_activity_ttl(
            seed_dir / f"{seed_name}_calibration_activity.ttl",
            run_name=seed_name, material_uri=material_uri,
        )
        _build_single_seed_card_ttl(
            seed_dir / f"{seed_name}_parameter_card.ttl",
            run_name=seed_name, material_uri=material_uri,
        )
        _build_training_card_json(seed_dir / "training_card.json")
        _build_assessment_csvs(seed_dir / "assessment")
        _write_minimal_checkpoint(seed_dir / "checkpoint_final.pt")
        seed_card_uris.append(f"{DYN_NS}{seed_name}_CalibCard")
        seed_activity_uris.append(f"{DYN_NS}{seed_name}_CalibActivity")

    _build_ensemble_activity_ttl(
        ensemble_dir / f"{ensemble_run_name}_calibration_activity.ttl",
        run_name=ensemble_run_name, ensemble_size=3,
        seed_activities=seed_activity_uris,
    )
    _build_ensemble_card_ttl(
        ensemble_dir / f"{ensemble_run_name}_parameter_card.ttl",
        run_name=ensemble_run_name, material_uri=material_uri,
        seed_card_uris=seed_card_uris,
    )

    return ensemble_dir


@pytest.mark.skipif(not _HAS_TORCH, reason="torch required for ensemble reconstruction")
class TestEnsembleHappyPath:
    """Verifies ensemble reconstruction builds an EnsembleResult correctly."""

    def test_material_resolved(self, ensemble_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        assert state.material_uri == f"{DYN_NS}A356"
        assert state.material_name == "A356"

    def test_ensemble_flag_and_size(self, ensemble_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        assert state.ensemble_enabled is True
        assert state.ensemble_size == 3
        assert state.is_ensemble() is True

    def test_training_result_is_ensemble(self, ensemble_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        from dynamat.models.calibration.pinn.ensemble.runner import EnsembleResult
        assert isinstance(state.training_result, EnsembleResult)

    def test_seed_results_count(self, ensemble_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        assert len(state.training_result.seed_results) == 3

    def test_consensus_params_from_card(self, ensemble_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        consensus = state.training_result.consensus_params
        assert consensus["A"] == pytest.approx(350.0)
        assert consensus["B"] == pytest.approx(275.0)
        assert consensus["m"] == pytest.approx(1.0)

    def test_param_iqr_from_card(self, ensemble_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        iqr = state.training_result.param_iqr
        assert iqr["A"] == pytest.approx(5.0)
        assert iqr["m"] == pytest.approx(0.02)

    def test_dqv_metrics_from_card(self, ensemble_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        assert state.training_result.param_spread == pytest.approx(0.05)
        assert state.training_result.surface_uncertainty == pytest.approx(12.0)
        assert state.training_result.adequacy_concordance == pytest.approx(0.80)

    def test_get_params_returns_consensus(self, ensemble_run_folder, fake_ontology_manager):
        """CalibrationState.get_params() resolves to consensus_params for ensemble."""
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        jc = state.get_params()
        assert jc is not None
        assert jc["A"] == pytest.approx(350.0)

    def test_output_dir_is_ensemble_folder(self, ensemble_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        assert state.output_dir == ensemble_run_folder

    def test_pinn_form_data_mined_from_seed(self, ensemble_run_folder, fake_ontology_manager):
        """Hyperparameter form data is read off the first seed activity (ensemble share config)."""
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        assert state.pinn_form_data is not None
        assert state.pinn_form_data[f"{DYN_NS}hasLearningRate"] == pytest.approx(0.001)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch required for run reconstruction")
class TestReloadedTests:
    """A reloaded run holds the tests it used, and no other.

    The gates find the tests saved since the run too.  The metrics the
    wizard recomputes on a loaded run would then describe another dataset
    than its card: the eight stored SS316 ensembles reloaded 25 tests where
    they had used 22 or 19.
    """

    _ENSEMBLE = "PINN_A356_Ensemble_001"
    _SEEDS = ("PINN_A356_002", "PINN_A356_003", "PINN_A356_004")

    @staticmethod
    def _uri(number):
        return f"{DYN_NS}DYNML_A356_000{number}_SHPBTest"

    @pytest.fixture
    def stored(self, fake_ontology_manager, monkeypatch):
        """Five tests on disk: 1-4 in batch A, 5 in batch B; returns the manager."""
        from dynamat.ontology.query import calibration_experiment_loader as mod

        def one(number):
            values = np.array([0.0, 0.1 * number])
            test = mod.TestData(
                test_uri=self._uri(number), specimen_uri=f"{DYN_NS}S{number}",
                test_id=f"T{number}", specimen_id=f"S{number}",
                time=values, stress=values, strain=values,
                strain_rate=np.array([1e3, 2e3]), T_star=values, w_point=np.ones(2),
            )
            entry = mod.TestManifestEntry(
                test_uri=test.test_uri, specimen_uri=test.specimen_uri,
                test_id=test.test_id, specimen_id=test.specimen_id, included=True,
            )
            return test, entry

        class Loader:
            def __init__(self, _om):
                pass

            def load(self, material_uri, batch_uris=None, **_kwargs):
                numbers = (1, 2, 3, 4) if batch_uris == [f"{DYN_NS}BatchA"] else (1, 2, 3, 4, 5)
                tests, manifest = zip(*map(one, numbers))
                return mod.CalibrationDataset(
                    material_uri=material_uri, material_name="A356",
                    tests=list(tests), manifest=list(manifest),
                    density=2700.0, specific_heat=896.0, melting_point=933.0, T_room=293.0,
                    jc_bounds=mod.ParameterBounds(bounds={
                        "A": (100.0, 500.0), "B": (100.0, 500.0),
                        "n": (0.1, 1.0), "C": (0.001, 0.1), "m": (0.5, 1.5)}),
                )

        monkeypatch.setattr(mod, "CalibrationExperimentLoader", Loader)
        return fake_ontology_manager

    def _record(self, run_dir, *, tests=(), batches=(), excluded=()):
        """Add the run's tests and its selection to its stored activity."""
        path = run_dir / f"{run_dir.name}_calibration_activity.ttl"
        graph = Graph().parse(path, format="turtle")
        activity = URIRef(f"{DYN_NS}{run_dir.name}_CalibActivity")
        for number in tests:
            graph.add((activity, URIRef(PROV + "wasInformedBy"), URIRef(self._uri(number))))
        config = graph.value(activity, URIRef(DYN_NS + "hasCalibrationConfig"))
        if config is None and (batches or excluded):
            config = BNode()
            graph.add((activity, URIRef(DYN_NS + "hasCalibrationConfig"), config))
        for batch in batches:
            graph.add((config, URIRef(DYN_NS + "hasSpecimenBatchFilter"), URIRef(DYN_NS + batch)))
        for number in excluded:
            graph.add((config, URIRef(DYN_NS + "hasExcludedTest"), URIRef(self._uri(number))))
        graph.serialize(destination=str(path), format="turtle")

    def _numbers(self, uris):
        return [int(uri.removesuffix("_SHPBTest")[-1]) for uri in uris or ()]

    def test_a_test_saved_since_the_run_is_left_out(self, single_seed_run_folder, stored):
        self._record(single_seed_run_folder, tests=(1, 2), batches=["BatchA"], excluded=(3,))
        state = CalibrationState.from_run_folder(single_seed_run_folder, stored)
        assert self._numbers(t.test_uri for t in state.dataset.tests) == [1, 2]
        # Normalised on the run's own tests: test 2 reaches 0.2, test 4 0.4.
        assert state.dataset.strain_range == pytest.approx((0.0, 0.2))

    def test_loading_the_data_again_does_not_bring_it_back(self, single_seed_run_folder, stored):
        """Page 2 loads by the gates and applies the state's exclusions."""
        self._record(single_seed_run_folder, tests=(1, 2), batches=["BatchA"], excluded=(3,))
        state = CalibrationState.from_run_folder(single_seed_run_folder, stored)
        assert self._numbers(state.excluded_test_uris) == [3, 4]
        again = state.dataset.as_loaded.with_exclusions(state.excluded_test_uris)
        assert self._numbers(t.test_uri for t in again.tests) == [1, 2]

    def test_a_run_that_lists_no_test_follows_its_gates(self, single_seed_run_folder, stored):
        self._record(single_seed_run_folder, batches=["BatchA"], excluded=(3,))
        state = CalibrationState.from_run_folder(single_seed_run_folder, stored)
        assert self._numbers(t.test_uri for t in state.dataset.tests) == [1, 2, 4]
        assert self._numbers(state.excluded_test_uris) == [3]

    def test_a_test_of_the_run_that_is_gone_is_logged(self, single_seed_run_folder, stored, caplog):
        self._record(single_seed_run_folder, tests=(1, 2, 9), batches=["BatchA"])
        state = CalibrationState.from_run_folder(single_seed_run_folder, stored)
        assert self._numbers(t.test_uri for t in state.dataset.tests) == [1, 2]
        assert ("PINN_A356_001: 1 of the 3 tests of the run do not load now: "
                "DYNML_A356_0009_SHPBTest") in caplog.text

    def test_an_ensemble_without_a_selection_reads_its_members(self, ensemble_run_folder, stored):
        """The stored ensembles: the tests on their record, the gates on their members'."""
        self._record(ensemble_run_folder, tests=(1, 2, 4))
        for name in self._SEEDS:
            self._record(ensemble_run_folder.parents[1] / "single_seed" / name,
                         tests=(1, 2, 4), batches=["BatchA"], excluded=(3,))
        state = CalibrationState.from_run_folder(ensemble_run_folder, stored)
        assert self._numbers(t.test_uri for t in state.dataset.tests) == [1, 2, 4]
        assert state.batch_uris == [f"{DYN_NS}BatchA"]
        assert self._numbers(state.excluded_test_uris) == [3]
        assert state.quality_measurement_criteria == {
            f"{DYN_NS}Metric_FBC_Plateau": (">=", 0.80)}

    def test_an_ensemble_s_own_selection_wins(self, ensemble_run_folder, stored):
        self._record(ensemble_run_folder, tests=(1, 2, 5), excluded=(3, 4))
        for name in self._SEEDS:
            self._record(ensemble_run_folder.parents[1] / "single_seed" / name, batches=["BatchA"])
        state = CalibrationState.from_run_folder(ensemble_run_folder, stored)
        assert self._numbers(t.test_uri for t in state.dataset.tests) == [1, 2, 5]
        assert state.batch_uris is None


class TestNetworkCheckpoint:
    """The network behind a run's card (the Shot Predictor's network option).

    A single-seed card names its checkpoint with ``export_snapshot``; an
    ensemble stands for its median member, named by ``median_seed_index``
    into ``per_seed`` and found back by its seed.
    """

    @staticmethod
    def _seed_members(ensemble_dir, seeds):
        members = sorted((ensemble_dir.parent.parent / "single_seed").iterdir())
        for member, seed in zip(members, seeds, strict=True):
            (member / "training_card.json").write_text(json.dumps({"seed": seed}))
        return members

    @staticmethod
    def _ensemble_card(ensemble_dir, card):
        (ensemble_dir / "training_card.json").write_text(json.dumps(card))

    def test_single_seed_uses_the_snapshot_its_card_names(self, tmp_path):
        run = tmp_path / "PINN_A356_002"
        run.mkdir()
        (run / "checkpoint_final.pt").touch()
        # A card older than the snapshot choice was exported from the last one.
        assert network_checkpoint(run, is_ensemble=False).name == "checkpoint_final.pt"
        (run / "training_card.json").write_text(json.dumps({"export_snapshot": "best_clean"}))
        with pytest.raises(ValueError, match="checkpoint_best_clean.pt"):
            network_checkpoint(run, is_ensemble=False)
        (run / "checkpoint_best_clean.pt").touch()
        assert network_checkpoint(run, is_ensemble=False).name == "checkpoint_best_clean.pt"

    def test_a_fit_has_no_network(self, tmp_path):
        run = tmp_path / "JCFIT_A356_001"
        run.mkdir()
        with pytest.raises(ValueError, match="no trained network"):
            network_checkpoint(run, is_ensemble=False)

    def test_members_are_the_card_s(self, ensemble_run_folder):
        members = self._seed_members(ensemble_run_folder, (7, 8, 9))
        assert set(ensemble_member_dirs(ensemble_run_folder)) == set(members)

    def test_an_ensemble_reads_its_median_member(self, ensemble_run_folder):
        members = self._seed_members(ensemble_run_folder, (7, 8, 9))
        (members[1] / "checkpoint_best_clean.pt").touch()
        # per_seed is in training order, not folder order.
        self._ensemble_card(ensemble_run_folder, {
            "median_seed_index": 2,
            "per_seed": [{"seed": 9, "export_snapshot": "final"},
                         {"seed": 7, "export_snapshot": "final"},
                         {"seed": 8, "export_snapshot": "best_clean"}],
        })
        assert network_checkpoint(ensemble_run_folder, is_ensemble=True) == (
            members[1] / "checkpoint_best_clean.pt")

    def test_an_ensemble_without_its_median_member(self, ensemble_run_folder):
        self._seed_members(ensemble_run_folder, (7, 8, 9))
        self._ensemble_card(ensemble_run_folder, {"per_seed": [{"seed": 7}]})
        with pytest.raises(ValueError, match="does not name its median member"):
            network_checkpoint(ensemble_run_folder, is_ensemble=True)
        self._ensemble_card(ensemble_run_folder, {
            "median_seed_index": 0, "per_seed": [{"seed": 99}]})
        with pytest.raises(ValueError, match="seed 99"):
            network_checkpoint(ensemble_run_folder, is_ensemble=True)


class TestEnsembleDqvMetricNameContract:
    """Ensemble DQV metric names: writer, ontology, and loader stay in sync.

    Regression for the pre-fix bug where ``_reconstruct_ensemble_result``
    looked up ``"Metric_ParamSpread"`` (etc.) while ``EnsembleRunner``
    emitted ``dyn:ParamSpreadMetric`` — the lookup always missed, so all
    three ensemble metrics silently reloaded as 0.0.  Torch-free: only
    the shared URI constant and the loader helper are exercised.
    """

    def test_metric_uris_declared_in_ontology(self):
        """Each shared metric URI is a dqv:Metric individual in the T-Box TTL."""
        from dynamat.models.calibration.pinn.ensemble.runner import (
            ENSEMBLE_DQV_METRIC_URIS,
        )
        import dynamat.ontology as ontology_pkg

        ttl_path = (
            Path(ontology_pkg.__file__).parent
            / "class_individuals" / "jc_calibration_individuals.ttl"
        )
        g = Graph()
        g.parse(str(ttl_path), format="turtle")
        declared = {
            str(s).rsplit("#", 1)[-1]
            for s in g.subjects(RDF.type, URIRef(f"{DQV}Metric"))
        }
        for prefixed_uri in ENSEMBLE_DQV_METRIC_URIS.values():
            local_name = prefixed_uri.split(":", 1)[1]
            assert local_name in declared, (
                f"{prefixed_uri} emitted by EnsembleRunner is not declared "
                f"as a dqv:Metric individual in {ttl_path.name}"
            )

    def test_loader_reads_writer_emitted_metric_names(self):
        """A card carrying the runner's metric URIs reloads with non-zero values."""
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            _run_folder_loader,
        )
        from dynamat.models.calibration.pinn.ensemble.runner import (
            ENSEMBLE_DQV_METRIC_URIS,
        )

        g = Graph()
        card = URIRef(f"{DYN_NS}EnsembleCard_Contract")
        values = {
            "param_spread": 0.07,
            "surface_uncertainty": 9.5,
            "adequacy_concordance": 0.66,
        }
        for field, prefixed_uri in ENSEMBLE_DQV_METRIC_URIS.items():
            meas = BNode()
            g.add((card, URIRef(f"{DQV}hasQualityMeasurement"), meas))
            g.add((meas, URIRef(f"{DQV}isMeasurementOf"),
                   URIRef(DYN_NS + prefixed_uri.split(":", 1)[1])))
            g.add((meas, URIRef(f"{DQV}value"),
                   Literal(values[field], datatype=XSD.double)))

        fake_model = SimpleNamespace(param_map={})
        result = _run_folder_loader._reconstruct_ensemble_result(
            g, card, Path("unused_run_dir"), [], fake_model,
        )
        assert result.param_spread == pytest.approx(0.07)
        assert result.surface_uncertainty == pytest.approx(9.5)
        assert result.adequacy_concordance == pytest.approx(0.66)


# ===========================================================================
# SimplifiedFit (Fit) single-seed reconstruction — no checkpoint, torch-free
# ===========================================================================

def _build_simplified_activity_ttl(path, *, run_name, material_uri):
    """Hand-write a minimal SimplifiedFit activity TTL (no checkpoint run)."""
    g = Graph()
    g.bind("dyn", DYN_NS)
    g.bind("prov", PROV)

    activity = URIRef(f"{DYN_NS}{run_name}_CalibActivity")
    g.add((activity, RDF.type, URIRef(DYN_NS + 'JCCalibrationActivity')))
    g.add((activity, RDF.type, OWL.NamedIndividual))
    g.add((activity, URIRef(DYN_NS + 'hasMethod'), URIRef(DYN_NS + 'SimplifiedFit')))
    g.add((activity, URIRef(PROV + "startedAtTime"),
           Literal("2026-06-18T09:00:00", datatype=XSD.dateTime)))

    # SimplifiedFit hyperparameter config BNode — optimizer method now an
    # IRI (Option B); other fields are plain literals.
    hp = BNode()
    g.add((activity, URIRef(DYN_NS + 'hasHyperparameterConfig'), hp))
    g.add((hp, RDF.type, URIRef(DYN_NS + 'SimplifiedFitHyperparameterConfig')))
    g.add((hp, URIRef(DYN_NS + 'hasOptimizerMethod'),
           URIRef(DYN_NS + 'OptimizerMethod_TRF')))
    g.add((hp, URIRef(DYN_NS + 'hasFTol'),
           Literal(1e-8, datatype=XSD.double)))

    g.serialize(destination=str(path), format="turtle")


def _build_simplified_training_card_json(path):
    """training_card.json for a SimplifiedFit run, incl. convergence block."""
    data = {
        "method": "SimplifiedFit",
        "material_name": "A356",
        "seed": 0,
        "jc_params": {"A": 350.0, "B": 275.0, "n": 0.36, "C": 0.022, "m": 1.0},
        "standard_errors": {"A": 1.0, "B": 2.0, "n": 0.01, "C": 0.001, "m": 0.05},
        "correlation_matrix": [[1.0, 0.0, 0.0, 0.0, 0.0],
                               [0.0, 1.0, 0.0, 0.0, 0.0],
                               [0.0, 0.0, 1.0, 0.0, 0.0],
                               [0.0, 0.0, 0.0, 1.0, 0.0],
                               [0.0, 0.0, 0.0, 0.0, 1.0]],
        "residual_variance": 12.3,
        "identifiability_flag_m": "identified",
        "n_tests": 13,
        "n_points": 5000,
        "optimizer": {
            "type": "scipy.optimize.least_squares",
            "method": "trf",
            "success": True,
            "message": "`ftol` termination condition is satisfied.",
            "cost": 1234.5,
            "optimality": 1e-9,
            "nfev": 42,
            "njev": 40,
        },
    }
    path.write_text(json.dumps(data))


@pytest.fixture
def simplified_run_folder(tmp_path):
    """Build a minimal SimplifiedFit single-seed run folder (no checkpoint)."""
    material_root = tmp_path / "A356"
    single_seed_root = material_root / 'single_seed'
    run_name = "FIT_A356_001"
    run_dir = single_seed_root / run_name
    run_dir.mkdir(parents=True)

    material_uri = f'{DYN_NS}A356'
    _build_simplified_activity_ttl(
        run_dir / f"{run_name}_calibration_activity.ttl",
        run_name=run_name, material_uri=material_uri,
    )
    _build_single_seed_card_ttl(
        run_dir / f"{run_name}_parameter_card.ttl",
        run_name=run_name, material_uri=material_uri,
    )
    _build_simplified_training_card_json(run_dir / 'training_card.json')
    _build_assessment_csvs(run_dir / 'assessment')
    # Deliberately NO checkpoint_final.pt — SimplifiedFit has none.
    return run_dir


class TestSimplifiedFitReconstruction:
    """SimplifiedFit reloads a FitResult-shaped result without a checkpoint."""

    def test_method_uri_is_simplified(self, simplified_run_folder, fake_ontology_manager):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            METHOD_SIMPLIFIED_FIT,
        )
        state = CalibrationState.from_run_folder(
            simplified_run_folder, fake_ontology_manager,
        )
        assert state.method_uri == METHOD_SIMPLIFIED_FIT

    def test_training_result_is_fitresult(self, simplified_run_folder, fake_ontology_manager):
        from dynamat.models.calibration.fit.core.fit import FitResult
        state = CalibrationState.from_run_folder(
            simplified_run_folder, fake_ontology_manager,
        )
        assert isinstance(state.training_result, FitResult)

    def test_params_roundtrip(self, simplified_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            simplified_run_folder, fake_ontology_manager,
        )
        jc = state.get_params()
        assert jc["A"] == pytest.approx(350.0)
        assert jc["m"] == pytest.approx(1.0)

    def test_convergence_block_roundtrip(self, simplified_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            simplified_run_folder, fake_ontology_manager,
        )
        fit = state.training_result
        assert fit.success is True
        assert fit.nfev == 42
        assert fit.njev == 40
        assert fit.cost == pytest.approx(1234.5)
        assert fit.n_tests == 13
        assert fit.n_points == 5000

    def test_uncertainty_reconstructed(self, simplified_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            simplified_run_folder, fake_ontology_manager,
        )
        assert state.uncertainty["identifiability_flag_m"] == "identified"
        assert state.get_standard_errors()["A"] == pytest.approx(1.0)
        assert state.uncertainty["correlation_matrix"].shape == (5, 5)

    def test_assessment_reconstructed(self, simplified_run_folder, fake_ontology_manager):
        state = CalibrationState.from_run_folder(
            simplified_run_folder, fake_ontology_manager,
        )
        assert len(state.assessment["per_test"]) == 2

    def test_no_checkpoint_required(self, simplified_run_folder, fake_ontology_manager):
        # The whole point: SimplifiedFit reloads with no checkpoint_final.pt.
        assert not (simplified_run_folder / "checkpoint_final.pt").exists()
        state = CalibrationState.from_run_folder(
            simplified_run_folder, fake_ontology_manager,
        )
        assert state.training_result is not None


# ===========================================================================
# Model-awareness of the run-folder parser (P6b-reload): a ZA run's
# parameter card + activity classes are recognised so the loader opens it
# under the right family.
# ===========================================================================

class TestRunFolderModelAwareness:

    def test_resolve_run_model_detects_za(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            _resolve_run_model,
        )
        g = Graph()
        card = URIRef(f"{DYN_NS}ZACard_1")
        g.add((card, RDF.type, URIRef(f"{DYN_NS}ZAParameterCard")))
        bn = BNode()
        g.add((card, URIRef(f"{DYN_NS}hasZAYieldStrength"), bn))
        g.add((bn, URIRef(f"{QUDT}numericValue"), Literal(120.0, datatype=XSD.double)))
        model = _resolve_run_model(g, card)
        assert model.family == "zerilli_armstrong"
        assert model.activity_class == "dyn:ZACalibrationActivity"

    def test_find_parameter_card_subject_za_single_seed(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            _find_parameter_card_subject,
        )
        g = Graph()
        card = URIRef(f"{DYN_NS}ZACard_2")
        g.add((card, RDF.type, URIRef(f"{DYN_NS}ZAParameterCard")))
        found = _find_parameter_card_subject(
            g, ttl_path=Path("x.ttl"), is_ensemble=False,
        )
        assert found == card

    def test_find_parameter_card_subject_za_ensemble(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            _find_parameter_card_subject,
        )
        g = Graph()
        card = URIRef(f"{DYN_NS}ZAEnsCard_1")
        g.add((card, RDF.type, URIRef(f"{DYN_NS}ZAEnsembleParameterCard")))
        found = _find_parameter_card_subject(
            g, ttl_path=Path("x.ttl"), is_ensemble=True,
        )
        assert found == card

    def test_locate_activity_ttl_detects_za_ensemble(self, tmp_path):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            _locate_activity_ttl,
        )
        g = Graph()
        act = URIRef(f"{DYN_NS}ZAEnsAct_1")
        g.add((act, RDF.type, URIRef(f"{DYN_NS}ZAEnsembleCalibrationActivity")))
        path = tmp_path / "run_calibration_activity.ttl"
        g.serialize(destination=str(path), format="turtle")
        _, is_ensemble = _locate_activity_ttl(tmp_path)
        assert is_ensemble is True

    def test_read_identifiability_flags_off_qv_bnodes(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            _read_identifiability_flags,
        )
        from dynamat.models.constitutive import get_model

        g = Graph()
        card = URIRef(f"{DYN_NS}Card_ident")
        # A's QV carries the per-param flag; C's does not.
        a_qv = BNode()
        g.add((card, URIRef(f"{DYN_NS}hasJCYieldStrength"), a_qv))
        g.add((a_qv, URIRef(f"{DYN_NS}hasIdentifiabilityFlag"), Literal("unidentifiable")))
        c_qv = BNode()
        g.add((card, URIRef(f"{DYN_NS}hasStrainRateCoefficient"), c_qv))
        flags = _read_identifiability_flags(g, card, get_model("johnson_cook"))
        assert flags == {"A": "unidentifiable"}

    def test_enrich_identifiability_backfills_when_json_absent(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            _enrich_identifiability_from_card,
        )
        from dynamat.models.constitutive import get_model

        g = Graph()
        card = URIRef(f"{DYN_NS}Card_ident2")
        a_qv = BNode()
        g.add((card, URIRef(f"{DYN_NS}hasJCYieldStrength"), a_qv))
        g.add((a_qv, URIRef(f"{DYN_NS}hasIdentifiabilityFlag"), Literal("identified")))
        # JSON had no uncertainty → TTL flags create the dict.
        unc = _enrich_identifiability_from_card(
            None, g, card, get_model("johnson_cook"),
        )
        assert unc["identifiability_flags"] == {"A": "identified"}
        # JSON-sourced flags win when already present.
        unc2 = _enrich_identifiability_from_card(
            {"identifiability_flags": {"A": "poorly_identified"}},
            g, card, get_model("johnson_cook"),
        )
        assert unc2["identifiability_flags"] == {"A": "poorly_identified"}


# ============================================================================
# _reconstruct_uncertainty -- estimator basis round-trip
# ============================================================================

class TestReconstructUncertaintyBasis:
    """Reopening a run must not silently relabel its error bars.

    ``models.calibration.io.ttl_writer.uncertainty_source`` reads exactly
    ``uncertainty_source`` / ``uncertainty_basis``.  If the loader drops
    them, a reopened cluster-robust run re-exports with no
    ``dyn:hasUncertaintySource`` triple -- which reads as the i.i.d.
    estimator it replaced.  The values would be right and the label wrong.
    """

    @staticmethod
    def _reconstruct(json_data):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            _run_folder_loader as loader,
        )
        return loader._reconstruct_uncertainty(json_data)

    def test_basis_fields_round_trip(self):
        out = self._reconstruct({
            "standard_errors": {"A": 26.8},
            "standard_errors_curvature": {"A": 0.536},
            "uncertainty_source": "cluster_robust",
            "uncertainty_basis": "cluster_robust",
            "n_clusters": 22,
        })
        assert out["standard_errors"] == {"A": 26.8}
        assert out["standard_errors_curvature"] == {"A": 0.536}
        assert out["uncertainty_source"] == "cluster_robust"
        assert out["uncertainty_basis"] == "cluster_robust"
        assert out["n_clusters"] == 22

    def test_reexport_stamp_survives_the_round_trip(self):
        """End to end: JSON on disk -> state -> the writer's stamp."""
        from dynamat.models.calibration.io.ttl_writer import uncertainty_source

        out = self._reconstruct({
            "standard_errors": {"A": 26.8},
            "uncertainty_basis": "cluster_robust",
        })
        assert uncertainty_source(out) == "cluster_robust"

    def test_robust_correlation_matrix_becomes_an_array(self):
        out = self._reconstruct({
            "standard_errors": {"A": 1.0},
            "robust_correlation_matrix": [[1.0, 0.73], [0.73, 1.0]],
        })
        assert out["robust_correlation_matrix"].shape == (2, 2)

    def test_pre_2026_08_card_reconstructs_without_the_new_keys(self):
        """Back-compat: an older card simply carries no basis."""
        out = self._reconstruct({"standard_errors": {"A": 0.53}})
        assert out["standard_errors"] == {"A": 0.53}
        for key in ("uncertainty_source", "uncertainty_basis", "n_clusters",
                    "standard_errors_curvature"):
            assert key not in out


# ===========================================================================
# The network the card describes: its export snapshot's checkpoint
# ===========================================================================

_SNAPSHOT_PARAMS = {"A": 410.0, "B": 300.0, "n": 0.4, "C": 0.03, "m": 1.1}


def _write_snapshot_checkpoint(path):
    """A ``best_clean`` checkpoint: other weights and parameters, an earlier epoch."""
    import torch

    _write_minimal_checkpoint(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["network_state"] = {
        k: v + 1.0 if v.is_floating_point() else v
        for k, v in payload["network_state"].items()
    }
    payload.update(
        jc_params=dict(_SNAPSHOT_PARAMS),
        sigmoid_values={k: 0.25 for k in _SNAPSHOT_PARAMS},
        epoch=900, converged=False, convergence_epoch=None, tag="best_clean",
    )
    torch.save(payload, path)
    return payload


def _name_export_snapshot(run_dir, stage):
    """Record *stage* as the run's export snapshot on its training card."""
    path = run_dir / "training_card.json"
    data = json.loads(path.read_text())
    data["export_snapshot"] = stage
    path.write_text(json.dumps(data))


@pytest.mark.skipif(not _HAS_TORCH, reason="torch required for run-folder reconstruction")
class TestExportSnapshotNetwork:

    def test_parameters_are_the_snapshots(self, single_seed_run_folder, fake_ontology_manager):
        _write_snapshot_checkpoint(single_seed_run_folder / "checkpoint_best_clean.pt")
        _name_export_snapshot(single_seed_run_folder, "best_clean")
        tr = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager).training_result
        assert tr.jc_params == _SNAPSHOT_PARAMS
        assert tr.sigmoid_values["A"] == 0.25

    def test_network_is_the_snapshots(self, single_seed_run_folder, fake_ontology_manager):
        import torch

        payload = _write_snapshot_checkpoint(
            single_seed_run_folder / "checkpoint_best_clean.pt")
        _name_export_snapshot(single_seed_run_folder, "best_clean")
        tr = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager).training_result
        loaded = tr.network.state_dict()
        for key, value in payload["network_state"].items():
            assert torch.equal(loaded[key], value), key

    def test_training_record_is_the_last_epochs(self, single_seed_run_folder, fake_ontology_manager):
        _write_snapshot_checkpoint(single_seed_run_folder / "checkpoint_best_clean.pt")
        _name_export_snapshot(single_seed_run_folder, "best_clean")
        tr = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager).training_result
        assert (tr.final_epoch, tr.converged, tr.convergence_epoch) == (1500, True, 1200)
        assert (tr.best_data_loss, tr.best_phys_loss) == (0.001, 0.005)

    def test_no_snapshot_named_is_the_last_epoch(self, single_seed_run_folder, fake_ontology_manager):
        # A run older than the snapshot choice was exported from its last checkpoint.
        _write_snapshot_checkpoint(single_seed_run_folder / "checkpoint_best_clean.pt")
        tr = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager).training_result
        assert tr.jc_params["A"] == 350.0

    def test_missing_snapshot_checkpoint_does_not_load(
        self, single_seed_run_folder, fake_ontology_manager,
    ):
        # Loading the last epoch instead would put its parameters under the
        # snapshot's label on the next re-save.
        _name_export_snapshot(single_seed_run_folder, "best_clean")
        with pytest.raises(ValueError, match="checkpoint_best_clean.pt"):
            CalibrationState.from_run_folder(single_seed_run_folder, fake_ontology_manager)

    def test_ensemble_members_hold_their_snapshots(self, ensemble_run_folder, fake_ontology_manager):
        # The members are what "Build Ensemble from selection" takes its
        # consensus over.
        seeds = ensemble_run_folder.parents[1] / "single_seed"
        for seed_dir in sorted(p for p in seeds.iterdir() if p.is_dir()):
            _write_snapshot_checkpoint(seed_dir / "checkpoint_best_clean.pt")
            _name_export_snapshot(seed_dir, "best_clean")
        state = CalibrationState.from_run_folder(ensemble_run_folder, fake_ontology_manager)
        members = state.training_result.seed_results
        assert len(members) == 3
        for member in members:
            assert member.training_result.jc_params == _SNAPSHOT_PARAMS
            assert member.snapshot_stage == "best_clean"


# ===========================================================================
# Quality values and the surface profile come from the card
# ===========================================================================

from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (  # noqa: E402
    _quality_from_card,
)


def _card_with_quality(values, profile=None):
    """A card graph stating *values* (metric local name -> value)."""
    g = Graph()
    card = URIRef(DYN_NS + "PINN_A356_001_CalibCard")
    g.add((card, RDF.type, URIRef(DYN_NS + "JCParameterCard")))
    for local, value in values.items():
        meas = BNode()
        g.add((card, URIRef(DQV + "hasQualityMeasurement"), meas))
        g.add((meas, URIRef(DQV + "isMeasurementOf"), URIRef(DYN_NS + local)))
        g.add((meas, URIRef(DQV + "value"), Literal(value, datatype=XSD.double)))
    if profile is not None:
        g.add((card, URIRef(DYN_NS + "usedSurfaceProfile"), URIRef(DYN_NS + profile)))
    return g, card


def _stale_assessment():
    """What a CSV written before the card was re-scored reads as."""
    return {
        "per_test": [{"test_id": "T001", "RMSE": 5.5}],
        "summary": {
            "RMSE_median": 5.8, "RMSE_iqr": 0.6, "n_tests": 2,
            "surface_gate_passed": 1.0, "surface_f_temp_ratio": 0.9,
            "surface_profile": "JC", "surface_profile_version": "2026-08-11",
        },
        "per_test_arrays": {},
    }


class TestQualityFromCard:

    def test_card_values_win(self):
        g, card = _card_with_quality(
            {"RMSEMetric": 6.1, "SurfaceGateMetric": 0.0, "SurfaceFRateMonotoneMetric": 1.0},
            profile="JCSurfaceProfile_2026_08_14",
        )
        out = _quality_from_card(_stale_assessment(), g, card, "run")
        assert out["summary"] == {
            "RMSE_median": 6.1, "RMSE_iqr": 0.6, "n_tests": 2,
            "surface_gate_passed": 0.0, "surface_f_rate_fall": 1.0,
            "surface_profile": "JC", "surface_profile_version": "2026-08-14",
        }
        assert out["per_test"] == [{"test_id": "T001", "RMSE": 5.5}]

    def test_a_value_the_card_does_not_state_is_dropped(self):
        # surface_f_temp_ratio is in the CSV only: a re-save must not add it.
        g, card = _card_with_quality({"RMSEMetric": 5.8})
        summary = _quality_from_card(_stale_assessment(), g, card, "run")["summary"]
        assert "surface_f_temp_ratio" not in summary
        assert "surface_gate_passed" not in summary

    def test_no_profile_link_no_profile(self):
        g, card = _card_with_quality({"RMSEMetric": 5.8})
        summary = _quality_from_card(_stale_assessment(), g, card, "run")["summary"]
        assert "surface_profile" not in summary
        assert "surface_profile_version" not in summary

    def test_a_card_without_quality_values_keeps_the_csv(self):
        g, card = _card_with_quality({})
        stale = _stale_assessment()
        assert _quality_from_card(stale, g, card, "run") is stale

    def test_a_run_without_csvs_takes_the_card(self):
        g, card = _card_with_quality({"CCCMetric": 0.97})
        out = _quality_from_card(None, g, card, "run")
        assert out["summary"] == {"CCC_median": 0.97}
        assert out["per_test"] == []

    def test_a_metric_no_writer_knows_is_logged(self, caplog):
        g, card = _card_with_quality({"RMSEMetric": 5.8, "FutureMetric": 1.0})
        with caplog.at_level("WARNING"):
            summary = _quality_from_card(_stale_assessment(), g, card, "PINN_X_001")["summary"]
        assert "FutureMetric" in caplog.text and "PINN_X_001" in caplog.text
        assert "FutureMetric" not in summary


class TestValidationFromCard:
    """The card's values over its validation set are read apart (H34)."""

    @staticmethod
    def _card(fit, validation):
        g, card = _card_with_quality(fit)
        for local, value in validation.items():
            meas = BNode()
            g.add((card, URIRef(DQV + "hasQualityMeasurement"), meas))
            g.add((meas, URIRef(DQV + "isMeasurementOf"), URIRef(DYN_NS + local)))
            g.add((meas, URIRef(DQV + "value"), Literal(value, datatype=XSD.double)))
            g.add((meas, URIRef(DQV + "computedOn"), URIRef(DYN_NS + "Run_ValidationSet")))
        return g, card

    def test_a_validation_value_does_not_overwrite_the_fits(self):
        g, card = self._card({"RMSEMetric": 6.1}, {"RMSEMetric": 31.0})
        out = _quality_from_card(_stale_assessment(), g, card, "run")
        assert out["summary"]["RMSE_median"] == 6.1
        assert out["validation_summary"] == {"RMSE_median": 31.0}

    def test_the_csv_keeps_its_count_and_spread(self):
        g, card = self._card({"RMSEMetric": 6.1}, {"RMSEMetric": 31.0})
        stale = {**_stale_assessment(),
                 "validation_summary": {"RMSE_median": 29.0, "RMSE_iqr": 3.0, "n_tests": 3}}
        out = _quality_from_card(stale, g, card, "run")
        assert out["validation_summary"] == {"RMSE_median": 31.0, "RMSE_iqr": 3.0, "n_tests": 3}

    def test_the_validation_csvs_are_read_back(self, tmp_path):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            _reconstruct_assessment,
        )
        out = tmp_path / "assessment"
        out.mkdir()
        (out / "per_test_metrics.csv").write_text("test_id,RMSE\nT1,5.0\n")
        (out / "material_summary.csv").write_text("RMSE_median,n_tests\n5.0,1\n")
        (out / "validation_per_test_metrics.csv").write_text("test_id,RMSE\nV1,30.0\n")
        (out / "validation_summary.csv").write_text("RMSE_median,n_tests\n30.0,1\n")
        assessment = _reconstruct_assessment(tmp_path)
        assert assessment["summary"] == {"RMSE_median": 5.0, "n_tests": 1}
        assert assessment["validation_per_test"] == [{"test_id": "V1", "RMSE": 30.0}]
        assert assessment["validation_summary"] == {"RMSE_median": 30.0, "n_tests": 1}

    def test_a_run_that_held_nothing_out(self, tmp_path):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
            _reconstruct_assessment,
        )
        (tmp_path / "assessment").mkdir()
        (tmp_path / "assessment" / "material_summary.csv").write_text("RMSE_median\n5.0\n")
        assessment = _reconstruct_assessment(tmp_path)
        assert assessment["validation_per_test"] == []
        assert assessment["validation_summary"] is None

    def test_no_values_on_the_card_none_on_a_resave(self):
        g, card = self._card({"RMSEMetric": 6.1}, {})
        stale = {**_stale_assessment(), "validation_summary": {"RMSE_median": 29.0}}
        assert _quality_from_card(stale, g, card, "run")["validation_summary"] is None


def _add_card_quality(card_path, values, profile):
    """Add quality values and a profile link to a hand-written card TTL."""
    g = Graph().parse(str(card_path), format="turtle")
    extra, _ = _card_with_quality(values, profile)
    card = next(g.subjects(RDF.type, URIRef(DYN_NS + "JCParameterCard")))
    for _s, p, o in extra.triples((URIRef(DYN_NS + "PINN_A356_001_CalibCard"), None, None)):
        if p != RDF.type:
            g.add((card, p, o))
    for triple in extra.triples((None, None, None)):
        if isinstance(triple[0], BNode):
            g.add(triple)
    g.serialize(destination=str(card_path), format="turtle")


_CARD_VALUES = {"RMSEMetric": 7.25, "SurfaceGateMetric": 0.0}


@pytest.mark.skipif(not _HAS_TORCH, reason="torch required for run-folder reconstruction")
class TestReloadedRunStatesTheCard:

    def test_single_seed(self, single_seed_run_folder, fake_ontology_manager):
        _add_card_quality(
            single_seed_run_folder / "PINN_A356_001_parameter_card.ttl",
            _CARD_VALUES, "JCSurfaceProfile_2026_08_14",
        )
        state = CalibrationState.from_run_folder(
            single_seed_run_folder, fake_ontology_manager,
        )
        summary = state.assessment["summary"]
        assert summary["RMSE_median"] == 7.25
        assert summary["surface_gate_passed"] == 0.0
        assert "CCC_median" not in summary  # the CSV's, not the card's
        assert summary["RMSE_iqr"] == 0.6 and summary["n_tests"] == 2
        assert (summary["surface_profile"], summary["surface_profile_version"]) == (
            "JC", "2026-08-14")

    def test_ensemble_seeds(self, ensemble_run_folder, fake_ontology_manager):
        seeds = ensemble_run_folder.parents[1] / "single_seed"
        for card_path in seeds.glob("*/*_parameter_card.ttl"):
            _add_card_quality(card_path, _CARD_VALUES, None)
        state = CalibrationState.from_run_folder(
            ensemble_run_folder, fake_ontology_manager,
        )
        for seed in state.training_result.seed_results:
            summary = seed.assessment["summary"]
            assert summary["RMSE_median"] == 7.25
            assert summary["surface_gate_passed"] == 0.0
            assert "CCC_median" not in summary
