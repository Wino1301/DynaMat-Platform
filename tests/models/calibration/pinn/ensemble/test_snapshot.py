"""Tests for ensemble snapshot re-derivation.

Covers :mod:`dynamat.models.calibration.pinn.ensemble.snapshot` — the
N-seed fan-out of the single-seed stage re-derivation plus the
consensus recomputed from it.

Two miniature :class:`PINNTrainer` runs stand in for an ensemble's
seeds (module-scoped, ~seconds).  Real training rather than mocks
because the point of the module is that a *different checkpoint*
yields a *different head*, which only a real optimizer trajectory
produces.  The miniature runs deliberately never latch
``best_clean`` — 40 epochs is far too short for the phase-3 monotone
probe to fire — which makes them the natural fixture for the
per-seed fallback contract; the mixed-stage tests synthesise a
``best_clean`` for one seed by copying its ``phase3_start``
checkpoint, a genuinely distinct network.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from dynamat.models.calibration.pinn.assessment.snapshot import SNAPSHOT_STAGES
from dynamat.models.calibration.pinn.ensemble._aggregation import (
    ADEQUACY_RATIO_THRESHOLD,
    adequacy_concordance,
    aggregate_params,
    param_spread,
    seed_adequacy_ratio_median,
    seed_rho_r_median,
    surface_uncertainty_grid,
)
from dynamat.models.calibration.pinn.ensemble.snapshot import (
    DEFAULT_ENSEMBLE_STAGE,
    FALLBACK_STAGE,
    available_ensemble_stages,
    rederive_ensemble_snapshot,
    rederive_seed_snapshot,
    resolve_seed_stage,
    set_seed_export_snapshot,
)

pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402

# Reuse the single-seed snapshot suite's miniature dataset / config —
# same trainer, same envelope, so an ensemble seed and a single-seed
# run in these tests are directly comparable.
from ..assessment.test_snapshot import (  # noqa: E402
    _make_config,
    _make_dataset,
)


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def mini_ensemble(tmp_path_factory):
    """Two trained miniature seed folders + the shared dataset/config.

    Different ``seed`` values so the two heads genuinely differ and
    the median / IQR / median-seed selection has something to chew on.
    """
    root = tmp_path_factory.mktemp("mini_ensemble")
    dataset = _make_dataset()
    seed_dirs = []
    for index, seed in enumerate((11, 22), start=1):
        seed_dir = root / f"seed_{index:02d}"
        seed_dir.mkdir()
        config = _make_config()
        PINNTrainer(dataset, config, output_dir=seed_dir, seed=seed).train()
        seed_dirs.append(seed_dir)
    return seed_dirs, dataset, _make_config()


@pytest.fixture
def mixed_ensemble(mini_ensemble, tmp_path):
    """Copy of the ensemble where only seed 1 carries ``best_clean``.

    Reproduces the latch-missed case: one seed can serve the
    requested stage, the other must fall back to ``final``.
    """
    seed_dirs, dataset, config = mini_ensemble
    copies = []
    for seed_dir in seed_dirs:
        target = tmp_path / seed_dir.name
        shutil.copytree(seed_dir, target)
        copies.append(target)
    shutil.copy(
        copies[0] / "checkpoint_phase3_start.pt",
        copies[0] / "checkpoint_best_clean.pt",
    )
    return copies, dataset, config


# ----------------------------------------------------------------------
# Stage resolution
# ----------------------------------------------------------------------

class TestResolveSeedStage:

    def test_default_stage_is_the_phase3_clean_latch(self):
        assert DEFAULT_ENSEMBLE_STAGE == "best_clean"
        assert DEFAULT_ENSEMBLE_STAGE in SNAPSHOT_STAGES
        assert FALLBACK_STAGE == "final"

    def test_present_stage_is_returned(self, mini_ensemble):
        seed_dirs, _dataset, _config = mini_ensemble
        assert resolve_seed_stage(seed_dirs[0], "phase3_start") == "phase3_start"

    def test_absent_stage_falls_back_to_final(self, mini_ensemble):
        """The latch never fired in a 40-epoch run — that is the case."""
        seed_dirs, _dataset, _config = mini_ensemble
        assert not (seed_dirs[0] / "checkpoint_best_clean.pt").exists()
        assert resolve_seed_stage(seed_dirs[0], "best_clean") == "final"

    def test_unknown_stage_raises(self, mini_ensemble):
        seed_dirs, _dataset, _config = mini_ensemble
        with pytest.raises(ValueError, match="Unknown snapshot stage"):
            resolve_seed_stage(seed_dirs[0], "not_a_stage")


class TestAvailableEnsembleStages:

    def test_union_in_canonical_order(self, mixed_ensemble):
        """A stage only one seed has is still offered — union, not intersection."""
        seed_dirs, _dataset, _config = mixed_ensemble
        stages = available_ensemble_stages(seed_dirs)
        assert stages == [s for s in SNAPSHOT_STAGES if s in set(stages)]
        assert "best_clean" in stages   # seed 1 only
        assert "final" in stages        # both

    def test_empty_for_no_seeds(self):
        assert available_ensemble_stages([]) == []


# ----------------------------------------------------------------------
# Per-seed re-derivation
# ----------------------------------------------------------------------

class TestRederiveSeedSnapshot:

    def test_records_requested_and_effective_stage(self, mini_ensemble):
        seed_dirs, dataset, config = mini_ensemble
        snapshot = rederive_seed_snapshot(
            seed_dirs[0], "best_clean", dataset, config=config,
            write_surfaces=False,
        )
        assert snapshot.requested_stage == "best_clean"
        assert snapshot.stage == "final"
        assert snapshot.fell_back is True

    def test_no_fallback_flag_when_stage_exists(self, mini_ensemble):
        seed_dirs, dataset, config = mini_ensemble
        snapshot = rederive_seed_snapshot(
            seed_dirs[0], "phase1_end", dataset, config=config,
            write_surfaces=False,
        )
        assert snapshot.stage == "phase1_end"
        assert snapshot.fell_back is False


# ----------------------------------------------------------------------
# Ensemble fan-out + consensus
# ----------------------------------------------------------------------

class TestRederiveEnsembleSnapshot:

    def test_consensus_is_the_median_of_the_snapshot_heads(self, mini_ensemble):
        """The consensus must come from the re-derived heads, not the finals."""
        seed_dirs, dataset, config = mini_ensemble
        bundle = rederive_ensemble_snapshot(
            seed_dirs, "phase1_end", dataset, config=config,
            write_surfaces=False,
        )
        expected, _iqr, _idx = aggregate_params(
            [s.jc_params for s in bundle.seeds]
        )
        assert bundle.consensus_params == pytest.approx(expected)

    def test_distinct_stages_yield_distinct_consensus(self, mini_ensemble):
        """Different stage in → different consensus out.

        Guards the whole point of the feature: if the stage argument
        were ignored, both calls would return the final-epoch median.
        """
        seed_dirs, dataset, config = mini_ensemble
        early = rederive_ensemble_snapshot(
            seed_dirs, "phase1_end", dataset, config=config,
            write_surfaces=False,
        )
        late = rederive_ensemble_snapshot(
            seed_dirs, "final", dataset, config=config,
            write_surfaces=False,
        )
        assert early.consensus_params != pytest.approx(late.consensus_params)

    def test_median_seed_index_is_within_range(self, mini_ensemble):
        seed_dirs, dataset, config = mini_ensemble
        bundle = rederive_ensemble_snapshot(
            seed_dirs, "final", dataset, config=config, write_surfaces=False,
        )
        assert 0 <= bundle.median_seed_index < len(bundle.seeds)

    def test_consensus_se_comes_from_the_median_seed(self, mini_ensemble):
        seed_dirs, dataset, config = mini_ensemble
        bundle = rederive_ensemble_snapshot(
            seed_dirs, "final", dataset, config=config, write_surfaces=False,
        )
        median = bundle.seeds[bundle.median_seed_index]
        assert bundle.consensus_se == pytest.approx(
            median.bundle.uncertainty["standard_errors"]
        )

    def test_dqv_metrics_are_populated(self, mini_ensemble):
        seed_dirs, dataset, config = mini_ensemble
        bundle = rederive_ensemble_snapshot(
            seed_dirs, "final", dataset, config=config, write_surfaces=False,
        )
        assert bundle.param_spread >= 0.0
        assert bundle.surface_uncertainty >= 0.0
        assert 0.0 <= bundle.adequacy_concordance <= 1.0
        assert len(bundle.surface_grid_data) == 50 * 20
        assert set(bundle.surface_grid_data[0]) == {
            "eps", "edot", "sigma_median", "sigma_iqr",
        }

    def test_uniform_stage_is_not_mixed(self, mini_ensemble):
        seed_dirs, dataset, config = mini_ensemble
        bundle = rederive_ensemble_snapshot(
            seed_dirs, "final", dataset, config=config, write_surfaces=False,
        )
        assert bundle.is_mixed is False
        assert bundle.fallback_seeds == []
        assert bundle.stage_summary() == "final"

    def test_uniform_fallback_reports_the_stage_it_actually_served(
        self, mini_ensemble,
    ):
        """No seed latched → the card may only claim ``final``.

        Recording the *requested* stage here would put a
        ``dyn:hasExportSnapshot "best_clean"`` on an ensemble whose
        every member describes the final epoch — the same
        card-names-a-network-nobody-has failure the snapshot work
        exists to close, just one level up.
        """
        seed_dirs, dataset, config = mini_ensemble
        bundle = rederive_ensemble_snapshot(
            seed_dirs, "best_clean", dataset, config=config,
            write_surfaces=False,
        )
        assert bundle.stages == ["final", "final"]
        assert bundle.is_mixed is False
        assert bundle.requested_stage == "best_clean"
        assert bundle.effective_stage() == "final"

    def test_genuinely_mixed_falls_back_to_the_requested_stage(
        self, mixed_ensemble,
    ):
        """No single honest answer → record the request, detail per seed."""
        seed_dirs, dataset, config = mixed_ensemble
        bundle = rederive_ensemble_snapshot(
            seed_dirs, "best_clean", dataset, config=config,
            write_surfaces=False,
        )
        assert bundle.is_mixed is True
        assert bundle.effective_stage() == "best_clean"

    def test_effective_stage_is_the_served_one_when_uniform(
        self, mini_ensemble,
    ):
        seed_dirs, dataset, config = mini_ensemble
        bundle = rederive_ensemble_snapshot(
            seed_dirs, "phase1_end", dataset, config=config,
            write_surfaces=False,
        )
        assert bundle.effective_stage() == "phase1_end"

    def test_partial_latch_is_reported_as_mixed(self, mixed_ensemble):
        """One seed has best_clean, one doesn't — the bundle says so."""
        seed_dirs, dataset, config = mixed_ensemble
        bundle = rederive_ensemble_snapshot(
            seed_dirs, "best_clean", dataset, config=config,
            write_surfaces=False,
        )
        assert bundle.requested_stage == "best_clean"
        assert bundle.stages == ["best_clean", "final"]
        assert bundle.is_mixed is True
        assert bundle.fallback_seeds == [seed_dirs[1].name]
        summary = bundle.stage_summary()
        assert "best_clean" in summary and "1/2" in summary

    def test_progress_callback_sees_every_seed(self, mini_ensemble):
        seed_dirs, dataset, config = mini_ensemble
        seen = []
        rederive_ensemble_snapshot(
            seed_dirs, "final", dataset, config=config, write_surfaces=False,
            on_seed=lambda i, n, d: seen.append((i, n, d.name)),
        )
        assert seen == [
            (1, 2, seed_dirs[0].name), (2, 2, seed_dirs[1].name),
        ]

    def test_surfaces_are_rewritten_in_place_when_requested(
        self, mixed_ensemble,
    ):
        seed_dirs, dataset, config = mixed_ensemble
        rederive_ensemble_snapshot(
            seed_dirs, "final", dataset, config=config,
            write_surfaces=True, tstar_ref=0.03,
        )
        for seed_dir in seed_dirs:
            surfaces = seed_dir / "surfaces"
            assert surfaces.is_dir()
            assert (surfaces / "sigma_vs_eps.csv").exists()

    def test_empty_seed_list_raises(self, mini_ensemble):
        _seed_dirs, dataset, config = mini_ensemble
        with pytest.raises(ValueError, match="no seed directories"):
            rederive_ensemble_snapshot([], "final", dataset, config=config)

    def test_unknown_stage_raises(self, mini_ensemble):
        seed_dirs, dataset, config = mini_ensemble
        with pytest.raises(ValueError, match="Unknown snapshot stage"):
            rederive_ensemble_snapshot(
                seed_dirs, "nope", dataset, config=config,
            )


# ----------------------------------------------------------------------
# Shared aggregation primitives
# ----------------------------------------------------------------------

class TestAggregationPrimitives:

    def test_param_spread_is_the_max_cv(self):
        seeds = [{"A": 100.0, "B": 1.0}, {"A": 100.0, "B": 3.0}]
        # A: cv 0; B: std 1.0 / mean 2.0 = 0.5
        assert param_spread(seeds) == pytest.approx(0.5)

    def test_param_spread_tolerates_a_zero_mean(self):
        assert param_spread([{"A": 1.0}, {"A": -1.0}]) == 0.0

    def test_param_spread_of_nothing_is_zero(self):
        assert param_spread([]) == 0.0

    def test_seed_rho_r_median_ignores_missing_values(self):
        assessment = {"per_test": [{"rho_r": -0.4}, {"rho_r": None}, {}]}
        assert seed_rho_r_median(assessment) == pytest.approx(0.4)

    def test_seed_rho_r_median_of_empty_is_adequate(self):
        assert seed_rho_r_median({"per_test": []}) == 0.0
        assert seed_rho_r_median(None) == 0.0

    def test_adequacy_concordance_counts_against_the_threshold(self):
        """Concordance gates on adequacy_ratio, NOT rho_r.

        Contract change 2026-08-05: rho_r is structurally ~1 at SHPB
        sampling density (25k points/test — lag-1 autocorrelation of
        smooth-curve residuals), so the old rho_r < 0.3 gate could
        never fire.  The gate now counts seeds whose median per-test
        ``adequacy_ratio`` (RMSE_r / RMSE) is below 1.0; rho_r stays
        an ungated CSV diagnostic.
        """
        below = {"per_test": [{"adequacy_ratio": ADEQUACY_RATIO_THRESHOLD - 0.5}]}
        above = {"per_test": [{"adequacy_ratio": ADEQUACY_RATIO_THRESHOLD + 0.5}]}
        assert adequacy_concordance([below, below, above]) == pytest.approx(2 / 3)

    def test_adequacy_concordance_ignores_rho_r(self):
        """A seed with catastrophic rho_r but a good adequacy_ratio is adequate."""
        seed = {"per_test": [{"rho_r": 0.9999, "adequacy_ratio": 0.2}]}
        assert adequacy_concordance([seed]) == 1.0

    def test_seed_adequacy_ratio_median_ignores_missing_values(self):
        assessment = {
            "per_test": [{"adequacy_ratio": 0.4}, {"adequacy_ratio": None}, {}],
        }
        assert seed_adequacy_ratio_median(assessment) == pytest.approx(0.4)

    def test_seed_adequacy_ratio_median_of_empty_is_adequate(self):
        assert seed_adequacy_ratio_median({"per_test": []}) == 0.0
        assert seed_adequacy_ratio_median(None) == 0.0

    def test_adequacy_concordance_of_nothing_is_zero(self):
        assert adequacy_concordance([]) == 0.0

    def test_surface_uncertainty_grid_is_zero_for_identical_networks(
        self, mini_ensemble,
    ):
        """One network repeated → no cross-seed spread anywhere."""
        seed_dirs, dataset, config = mini_ensemble
        snapshot = rederive_seed_snapshot(
            seed_dirs[0], "final", dataset, config=config,
            write_surfaces=False,
        )
        net = snapshot.bundle.network
        value, grid = surface_uncertainty_grid([net, net, net], dataset)
        assert value == pytest.approx(0.0)
        assert len(grid) == 50 * 20
        assert all(row["sigma_iqr"] == pytest.approx(0.0) for row in grid)

    def test_surface_uncertainty_grid_spans_the_data_envelope(
        self, mini_ensemble,
    ):
        seed_dirs, dataset, config = mini_ensemble
        snapshot = rederive_seed_snapshot(
            seed_dirs[0], "final", dataset, config=config,
            write_surfaces=False,
        )
        _value, grid = surface_uncertainty_grid(
            [snapshot.bundle.network], dataset,
        )
        eps = np.array([row["eps"] for row in grid])
        rates = np.array([row["edot"] for row in grid])
        assert eps.max() == pytest.approx(dataset.strain_range[1])
        assert rates.min() == pytest.approx(dataset.strain_rate_range[0])
        assert rates.max() == pytest.approx(dataset.strain_rate_range[1])

    def test_surface_uncertainty_grid_of_no_networks_is_empty(self):
        value, grid = surface_uncertainty_grid([], object())
        assert value == 0.0
        assert grid == []


# ----------------------------------------------------------------------
# Seed activity stage tag
# ----------------------------------------------------------------------

_DYN = "https://dynamat.utep.edu/ontology#"

_ACTIVITY_TEMPLATE = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:SEED_Activity a dyn:CalibrationActivity ;
    dyn:hasMethod dyn:PINN ;
    dyn:hasCalibrationConfig [ a dyn:CalibrationConfig ;
            dyn:hasSeed 7 %s ] .
"""


def _write_activity(tmp_path: Path, stage: str | None) -> Path:
    """A miniature seed activity, with or without the stage predicate."""
    tag = (
        f';\n            dyn:hasExportSnapshot "{stage}"^^xsd:string '
        if stage is not None else ""
    )
    path = tmp_path / "calibration_activity.ttl"
    path.write_text(_ACTIVITY_TEMPLATE % tag, encoding="utf-8")
    return path


def _stage_of(path: Path) -> str | None:
    """Read ``dyn:hasExportSnapshot`` back out of a TTL."""
    from rdflib import Graph, URIRef

    graph = Graph()
    graph.parse(str(path), format="turtle")
    for _s, _p, obj in graph.triples(
        (None, URIRef(f"{_DYN}hasExportSnapshot"), None)
    ):
        return str(obj)
    return None


class TestSetSeedExportSnapshot:
    """The stage tag must follow the cards a rebuild rewrites.

    Before this, a rebuild at ``final`` left the training-time
    ``"best_clean"`` on the seed activity and the export pre-flight
    compared final-epoch card values against the ``best_clean``
    checkpoint.
    """

    def test_retags_a_stale_stage(self, tmp_path):
        path = _write_activity(tmp_path, "best_clean")
        assert set_seed_export_snapshot(path, "final") is True
        assert _stage_of(path) == "final"

    def test_matching_stage_is_left_alone(self, tmp_path):
        path = _write_activity(tmp_path, "final")
        before = path.read_text(encoding="utf-8")
        assert set_seed_export_snapshot(path, "final") is False
        assert path.read_text(encoding="utf-8") == before

    def test_missing_predicate_is_added_to_the_config_node(self, tmp_path):
        """Pre-selector runs (< 2026-08-05) carry no such triple."""
        from rdflib import Graph, URIRef

        path = _write_activity(tmp_path, None)
        assert _stage_of(path) is None
        assert set_seed_export_snapshot(path, "best_clean") is True
        assert _stage_of(path) == "best_clean"

        # It must land on the CalibrationConfig BNode, where the
        # writers put it — not loose on the activity.
        graph = Graph()
        graph.parse(str(path), format="turtle")
        config = next(graph.objects(
            None, URIRef(f"{_DYN}hasCalibrationConfig"),
        ))
        assert (config, URIRef(f"{_DYN}hasExportSnapshot"), None) in graph

    def test_no_config_node_is_reported_not_raised(self, tmp_path):
        path = tmp_path / "calibration_activity.ttl"
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:X_Activity a dyn:CalibrationActivity .\n",
            encoding="utf-8",
        )
        assert set_seed_export_snapshot(path, "final") is False

    def test_only_the_stage_triple_changes(self, tmp_path):
        """The activity carries the whole provenance record; keep it."""
        from rdflib import Graph
        from rdflib.compare import graph_diff, to_isomorphic

        path = _write_activity(tmp_path, "best_clean")
        before = Graph().parse(str(path), format="turtle")
        set_seed_export_snapshot(path, "final")
        after = Graph().parse(str(path), format="turtle")

        _both, only_before, only_after = graph_diff(
            to_isomorphic(before), to_isomorphic(after),
        )
        assert [str(o) for _s, _p, o in only_before] == ["best_clean"]
        assert [str(o) for _s, _p, o in only_after] == ["final"]


class TestReadStoredCard:
    """``rewrite_seed_cards`` keeps a card's creation stamps (review finding H8).

    The retrofit rewrites each seed card from scratch; before H8 it
    wrote no stamps at all, erasing the card's creation provenance.
    Now it reads them back with ``_read_stored_card`` (with the active
    flag and the Fork lineage, 2026-10-19) and records the retrofit
    user as modifier.
    """

    def test_reads_creator_and_date_in_prefixed_form(self, tmp_path):
        from dynamat.models.calibration.pinn.ensemble.snapshot import (
            _read_stored_card,
        )

        path = tmp_path / "parameter_card.ttl"
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            "dyn:X_CalibCard a dyn:JCParameterCard ;\n"
            "    dyn:hasCreatedBy dyn:User_Test ;\n"
            '    dyn:hasCreatedDate "2026-08-01T10:00:00"^^xsd:dateTime .\n',
            encoding="utf-8",
        )
        assert _read_stored_card(path) == {
            "created_by": "dyn:User_Test",
            "created_date": "2026-08-01T10:00:00",
        }

    def test_reads_active_flag_and_lineage(self, tmp_path):
        from dynamat.models.calibration.pinn.ensemble.snapshot import (
            _read_stored_card,
        )

        path = tmp_path / "parameter_card.ttl"
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            "dyn:X_CalibCard a dyn:JCParameterCard ;\n"
            '    dyn:isActive "true"^^xsd:boolean ;\n'
            "    prov:wasDerivedFrom dyn:P_CalibCard ;\n"
            "    dyn:hasMAT224Table dyn:X_MAT224_1000s, dyn:X_MAT224_Table1 ;\n"
            "    dyn:hasCreatedBy dyn:User_Test .\n",
            encoding="utf-8",
        )
        assert _read_stored_card(path) == {
            "created_by": "dyn:User_Test",
            "is_active": True,
            "parent_card_uri": "dyn:P_CalibCard",
        }

    def test_reads_the_parents_checksum(self, tmp_path):
        from dynamat.models.calibration.pinn.ensemble.snapshot import (
            _read_stored_card,
        )

        path = tmp_path / "parameter_card.ttl"
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "dyn:X_CalibCard a dyn:JCParameterCard ;\n"
            "    prov:wasDerivedFrom dyn:P_CalibCard ;\n"
            "    prov:qualifiedDerivation [ a prov:Derivation ;\n"
            "        prov:entity dyn:P_CalibCard ;\n"
            '        dyn:hasChecksum "' + "7e" * 32 + '" ;\n'
            "        dyn:hasChecksumAlgorithm dyn:SHA256_ValueDigest ] ;\n"
            "    dyn:hasCreatedBy dyn:User_Test .\n",
            encoding="utf-8",
        )
        stored = _read_stored_card(path)
        assert stored["parent_card_uri"] == "dyn:P_CalibCard"
        assert stored["parent_card_digest"] == "7e" * 32

    def test_unstamped_or_unreadable_card_yields_empty(self, tmp_path):
        from dynamat.models.calibration.pinn.ensemble.snapshot import (
            _read_stored_card,
        )

        bare = tmp_path / "bare.ttl"
        bare.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:X_CalibCard a dyn:JCParameterCard .\n",
            encoding="utf-8",
        )
        assert _read_stored_card(bare) == {}
        assert _read_stored_card(tmp_path / "missing.ttl") == {}


class TestRewriteSeedCardsKeepsStanding:
    """A rewritten member card keeps what the snapshot does not change (2026-10-19).

    A loaded ensemble's seed folders are its members' exported runs; the
    rewrite used to write ``dyn:isActive false`` on each and drop its
    lineage, uncertainty source and surface profile.  Now: the active
    flag, the lineage and the creation stamps are kept; the uncertainty
    source and the surface profile follow the snapshot.  The card is
    written afresh, without the MAT_224 links: the wizard's
    ``rewrite_ensemble_artefacts`` keeps them while the values hold
    (2026-12-22; ``test_calibration_writer.py``).
    """

    def _member(self, tmp_path, writer):
        seed_dir = tmp_path / "SS316_007"
        seed_dir.mkdir()
        writer.write_parameter_card({
            "created_by": "dyn:User_Test",
            "created_date": "2026-08-01T10:00:00",
            "card_id": "SS316_007_CalibCard",
            "material_uri": "dyn:SS316",
            "activity_uri": "dyn:SS316_007_CalibActivity",
            "seed": 7,
            "is_active": True,
            "parent_card_uri": "dyn:SS316_003_CalibCard",
            "parent_card_digest": "9f" * 32,
            "jc_params": {"A": 300.0, "B": 900.0, "n": 0.5, "C": 0.02, "m": 1.0},
            "uncertainty_source": "hessian",
            "surface_profile_uri": "dyn:JCSurfaceProfile_2026_08_14",
            "mat224_tables": [{"uri": "SS316_007_MAT224_Table1",
                               "path": "mat224/mat224_table1.csv"}],
        }, seed_dir / "SS316_007_parameter_card.ttl")
        return seed_dir

    def test_member_card_keeps_its_standing(self, tmp_path, ontology_manager, caplog):
        import logging
        from types import SimpleNamespace

        from rdflib import Graph, Literal, URIRef
        from rdflib.namespace import PROV

        from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter
        from dynamat.models.calibration.pinn.ensemble.snapshot import rewrite_seed_cards
        from dynamat.ontology.card_digest import card_value_digest
        from dynamat.ontology.payload_checksum import (
            VALUE_DIGEST, read_checksums, read_derivations,
        )

        dyn = "https://dynamat.utep.edu/ontology#"
        seed_dir = self._member(tmp_path, CalibrationTTLWriter(ontology_manager))
        snapshot = SimpleNamespace(
            seed_dir=seed_dir, stage="final",
            jc_params={"A": 310.0, "B": 880.0, "n": 0.48, "C": 0.021, "m": 1.0},
            bundle=SimpleNamespace(
                uncertainty={"standard_errors": {"A": 5.0},
                             "uncertainty_basis": "cluster_robust"},
                assessment={"summary": {"surface_profile": "JC",
                                        "surface_profile_version": "2026-09-01"}},
                sigmoid_values=None, epoch=500,
            ),
        )
        with caplog.at_level(logging.WARNING):
            written = rewrite_seed_cards(
                SimpleNamespace(seeds=[snapshot]),
                [{"card_id": "SS316_007_CalibCard",
                  "activity_id": "SS316_007_CalibActivity", "seed": 7}],
                SimpleNamespace(material_uri="dyn:SS316", edot_ref=1.0, model=None),
                ontology_manager, [],
                modified_by="dyn:User_Retrofit",
            )
        card_path = seed_dir / "SS316_007_parameter_card.ttl"
        assert written == [card_path]
        g = Graph().parse(card_path, format="turtle")
        card = URIRef(dyn + "SS316_007_CalibCard")
        assert g.value(card, URIRef(dyn + "isActive")) == Literal(True)
        assert (card, PROV.wasDerivedFrom, URIRef(dyn + "SS316_003_CalibCard")) in g
        # The parent as it was read, not as it is now; the card's own checksum
        # is of its new values.
        assert read_derivations(g, card) == {dyn + "SS316_003_CalibCard": "9f" * 32}
        assert read_checksums(g, card, VALUE_DIGEST) == {card_value_digest(g, card)}
        assert (card, URIRef(dyn + "hasCreatedBy"), URIRef(dyn + "User_Test")) in g
        assert (card, URIRef(dyn + "hasModifiedBy"), URIRef(dyn + "User_Retrofit")) in g
        assert str(g.value(card, URIRef(dyn + "hasUncertaintySource"))) == "cluster_robust"
        assert (card, URIRef(dyn + "usedSurfaceProfile"),
                URIRef(dyn + "JCSurfaceProfile_2026_09_01")) in g
        # The card is written afresh: its MAT_224 links are the caller's to
        # keep (calibration_writer.rewrite_ensemble_artefacts).
        assert (card, URIRef(dyn + "hasMAT224Table"), None) not in g
        assert not any("MAT_224" in r.getMessage() for r in caplog.records)

    def test_fresh_seed_card_stays_inactive(self, tmp_path, ontology_manager):
        from types import SimpleNamespace

        from rdflib import Graph, Literal, URIRef

        from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter
        from dynamat.models.calibration.pinn.ensemble.snapshot import rewrite_seed_cards

        dyn = "https://dynamat.utep.edu/ontology#"
        seed_dir = tmp_path / "seed_01"
        seed_dir.mkdir()
        CalibrationTTLWriter(ontology_manager).write_parameter_card({
            "created_by": "dyn:User_Test", "card_id": "S_CalibCard",
            "material_uri": "dyn:SS316", "activity_uri": "dyn:S_CalibActivity",
            "is_active": False,
            "jc_params": {"A": 300.0, "B": 900.0, "n": 0.5, "C": 0.02, "m": 1.0},
        }, seed_dir / "parameter_card.ttl")
        snapshot = SimpleNamespace(
            seed_dir=seed_dir, stage="final",
            jc_params={"A": 301.0, "B": 900.0, "n": 0.5, "C": 0.02, "m": 1.0},
            bundle=SimpleNamespace(uncertainty={}, assessment={}, sigmoid_values=None,
                                   epoch=1),
        )
        rewrite_seed_cards(
            SimpleNamespace(seeds=[snapshot]),
            [{"card_id": "S_CalibCard", "activity_id": "S_CalibActivity"}],
            SimpleNamespace(material_uri="dyn:SS316", edot_ref=1.0, model=None),
            ontology_manager, [], modified_by="dyn:User_Test",
        )
        g = Graph().parse(seed_dir / "parameter_card.ttl", format="turtle")
        card = URIRef(dyn + "S_CalibCard")
        assert g.value(card, URIRef(dyn + "isActive")) == Literal(False)
        assert (card, URIRef(dyn + "hasUncertaintySource"), None) not in g
        assert (card, URIRef(dyn + "usedSurfaceProfile"), None) not in g


class TestEnsembleRunnerRequiresCreator:

    def test_missing_creator_raises_before_creating_output(self, tmp_path):
        from dynamat.models.calibration.pinn.ensemble.runner import EnsembleRunner

        out = tmp_path / "ens"
        with pytest.raises(ValueError, match="created_by"):
            EnsembleRunner(dataset=None, config=None, output_dir=out)
        assert not out.exists()
