"""Tests for the bounds-derivation engine + writer round trip.

The load-bearing test is :class:`TestRoundTrip`: a folder written by
:func:`write_bounds_derivation` must be discovered by
:func:`bounds_card_index.list_bounds_cards` and resolve through
:meth:`CalibrationExperimentLoader._resolve_folder_card` with the same
corridors and reference rate that went in.  That closes the
write → store → discover → resolve chain in one place; the hand-authored
fixture in ``test_bounds_card_index.py`` pins the same contract from the
reading side.

Validates that:
- the free fit recovers known JC parameters from synthetic data and
  reports them for every ``param_names`` entry (fixed ones at sigma 0);
- corridor proposal applies ``center +/- k*sigma``, clips at the
  physical floor, honours carry-over, and refuses a zero-sigma
  parameter without one;
- zero-weight (off-window) rows are dropped without changing the fit;
- the cluster bootstrap needs >= 3 tests, zeroes fixed params, and gives
  the same sigma whether its refits run serially or in parallel;
- every corridor on the card (5 parameters + 3 derivation spans) is a
  ``dyn:BoundsQuantityValue`` BNode, never ``qudt:QuantityValue``, stated
  in its property's storage unit and kind: the card passes the save
  gate's generated unit shapes, and the writer's units (each model's
  ``param_map``, the derivation-span table) are the T-Box's;
- value roles: the parameter corridors and the reference strain rate
  are specified, the derivation spans determined;
- slot allocation counts per family and never reuses an occupied slot;
- every window setting reaches the activity TTL, the equilibrium switch
  included;
- the card a derivation started from is recorded with the checksum of
  its values as read (a ``prov:qualifiedUsage``, as a calibration run
  records its bounds card); nothing more without a starting card or a
  checksum;
- the writer rejects partial and inverted corridors before touching disk;
- ``mark_superseded`` flips a folder card out of active selection.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dynamat.models.calibration.bounds.engine import (
    UnboundedFitResult,
    cluster_bootstrap_sigma,
    propose_corridors,
    run_unbounded_fit,
)
from dynamat.models.calibration.bounds.writer import (
    allocate_bounds_slot,
    mark_superseded,
    write_bounds_derivation,
)
from dynamat.models.constitutive import ParameterBounds, get_model
from dynamat.ontology.query.calibration_experiment_loader import (
    CalibrationDataset,
    TestData as SHPBTestData,
)

DYN = "https://dynamat.utep.edu/ontology#"
SS316 = f"{DYN}SS316"
TRUE = {"A": 600.0, "B": 1500.0, "n": 0.75, "C": 0.06, "m": 1.0}


def _make_test(uri: str, rate: float, seed: int = 0,
               peak: float = 0.35) -> SHPBTestData:
    """Synthetic JC-generated test at a constant rate, with noise."""
    rng = np.random.default_rng(seed)
    n = 200
    eps = np.linspace(1e-3, peak, n)
    tstar = np.linspace(0.0, 0.05, n)
    sigma = (
        (TRUE["A"] + TRUE["B"] * eps ** TRUE["n"])
        * (1.0 + TRUE["C"] * np.log(rate / 2000.0))
        * (1.0 - tstar ** TRUE["m"])
    ) + rng.normal(0.0, 5.0, n)
    return SHPBTestData(
        test_uri=uri, specimen_uri=uri + "/spec",
        test_id=uri.rsplit("/", 1)[-1], specimen_id="S",
        time=np.linspace(0.0, 1e-4, n),
        stress=sigma, strain=eps,
        strain_rate=np.full(n, rate),
        T_star=tstar, w_point=np.ones(n),
    )


def _dataset(n_tests: int = 6) -> CalibrationDataset:
    rates = np.geomspace(900.0, 4500.0, n_tests)
    tests = [_make_test(f"http://x/T{i}", float(r), seed=i)
             for i, r in enumerate(rates)]
    return CalibrationDataset(
        material_uri=SS316, material_name="SS316",
        tests=tests, manifest=[],
        density=7900.0, specific_heat=500.0,
        melting_point=1673.0, T_room=293.0,
        jc_bounds=ParameterBounds(bounds={}),
        edot_ref=2000.0,
    )


class TestUnboundedFit:

    def test_recovers_known_parameters(self):
        r = run_unbounded_fit(_dataset(), fixed_params={"m": 1.0})
        assert r.params["A"] == pytest.approx(TRUE["A"], rel=0.03)
        assert r.params["B"] == pytest.approx(TRUE["B"], rel=0.03)
        assert r.params["n"] == pytest.approx(TRUE["n"], rel=0.05)
        assert r.params["C"] == pytest.approx(TRUE["C"], rel=0.15)
        assert r.params["m"] == 1.0
        assert r.sigma["m"] == 0.0
        assert r.rms_residual == pytest.approx(5.0, rel=0.4)  # noise level

    def test_every_param_reported(self):
        r = run_unbounded_fit(_dataset(), fixed_params={"m": 1.0})
        assert list(r.params) == list(get_model("johnson_cook").param_names)
        assert list(r.sigma) == list(get_model("johnson_cook").param_names)

    def test_rejects_unknown_fixed_param(self):
        with pytest.raises(ValueError, match="not a johnson_cook parameter"):
            run_unbounded_fit(_dataset(), fixed_params={"Q": 1.0})

    def test_rejects_all_fixed(self):
        with pytest.raises(ValueError, match="nothing to fit"):
            run_unbounded_fit(
                _dataset(), fixed_params={k: 1.0 for k in "ABnCm"})

    def test_rejects_empty_dataset(self):
        from dataclasses import replace
        with pytest.raises(ValueError, match="no tests"):
            run_unbounded_fit(replace(_dataset(), tests=[]))

    def test_zero_weight_rows_do_not_change_the_fit(self):
        """Off-window rows are dropped before evaluation, exactly.

        Pads every test with zero-weight junk (wild stress, the record
        tails the loader masks out) and expects the identical fit —
        params, sigma, rms, and the point count the dof is taken from.
        """
        from dataclasses import replace
        ds = _dataset()
        padded = []
        for t in ds.tests:
            k = 300
            padded.append(replace(
                t,
                time=np.concatenate([t.time, np.linspace(2e-4, 3e-4, k)]),
                stress=np.concatenate([t.stress, np.full(k, 1e5)]),
                strain=np.concatenate([t.strain, np.full(k, 0.5)]),
                strain_rate=np.concatenate([t.strain_rate, np.full(k, 9e3)]),
                T_star=np.concatenate([t.T_star, np.full(k, 0.3)]),
                w_point=np.concatenate([t.w_point, np.zeros(k)]),
            ))
        a = run_unbounded_fit(ds, fixed_params={"m": 1.0})
        b = run_unbounded_fit(replace(ds, tests=padded),
                              fixed_params={"m": 1.0})
        assert b.n_effective == a.n_effective == 6 * 200
        for name in a.params:
            assert b.params[name] == pytest.approx(a.params[name], rel=1e-9)
            assert b.sigma[name] == pytest.approx(a.sigma[name], rel=1e-6)
        assert b.rms_residual == pytest.approx(a.rms_residual, rel=1e-9)


class TestProposal:

    def _result(self, **sigma):
        base = {"A": 20.0, "B": 100.0, "n": 0.05, "C": 0.01, "m": 0.0}
        base.update(sigma)
        return UnboundedFitResult(
            params=dict(TRUE), sigma=base, model_key="johnson_cook")

    def test_center_plus_minus_k_sigma(self):
        cor = propose_corridors(self._result(), k=2.0,
                                carry_over={"m": (0.9, 1.2)})
        assert cor["A"] == (pytest.approx(560.0), pytest.approx(640.0))
        assert cor["C"] == (pytest.approx(0.04), pytest.approx(0.08))

    def test_floor_clips_at_zero(self):
        cor = propose_corridors(self._result(C=0.05), k=2.0,
                                carry_over={"m": (0.9, 1.2)})
        assert cor["C"][0] == 0.0   # 0.06 - 0.10 < 0 -> clipped

    def test_carry_over_verbatim_and_zero_sigma_refused(self):
        cor = propose_corridors(self._result(), carry_over={"m": (0.9, 1.2)})
        assert cor["m"] == (0.9, 1.2)
        with pytest.raises(ValueError, match="no usable sigma"):
            propose_corridors(self._result())   # m sigma 0, no carry-over

    def test_sigma_override_wins(self):
        cor = propose_corridors(
            self._result(), k=2.0, carry_over={"m": (0.9, 1.2)},
            sigma_override={"A": 1.0, "B": 1.0, "n": 0.01, "C": 0.001,
                            "m": 0.0},
        )
        assert cor["A"] == (pytest.approx(598.0), pytest.approx(602.0))


class TestBootstrap:

    def test_sigma_is_finite_and_fixed_zeroed(self):
        sig = cluster_bootstrap_sigma(
            _dataset(), fixed_params={"m": 1.0}, n_replicates=12, seed=0)
        assert sig["m"] == 0.0
        for name in "ABnC":
            assert np.isfinite(sig[name]) and sig[name] > 0.0

    def test_needs_three_tests(self):
        with pytest.raises(ValueError, match=">= 3 tests"):
            cluster_bootstrap_sigma(_dataset(n_tests=2), n_replicates=5)

    def test_parallel_matches_serial(self):
        """Resamples are drawn up front, so scheduling can't move sigma."""
        kw = dict(fixed_params={"m": 1.0}, n_replicates=10, seed=3)
        serial = cluster_bootstrap_sigma(_dataset(), n_workers=1, **kw)
        parallel = cluster_bootstrap_sigma(_dataset(), n_workers=3, **kw)
        assert parallel == pytest.approx(serial, rel=1e-12)

    def test_progress_reaches_every_replicate(self):
        seen = []
        cluster_bootstrap_sigma(
            _dataset(), fixed_params={"m": 1.0}, n_replicates=10, seed=0,
            n_workers=2, progress_cb=lambda i, n: seen.append((i, n)),
        )
        assert [i for i, _ in seen] == list(range(10))
        assert {n for _, n in seen} == {10}


class TestSlotAllocation:

    def test_first_slot_and_increment(self, tmp_path):
        name, nnn = allocate_bounds_slot(tmp_path, "johnson_cook", "SS316")
        assert (name, nnn) == ("JCBOUNDS_SS316_001", 1)
        (tmp_path / "JCBOUNDS_SS316_001").mkdir()
        (tmp_path / "JCBOUNDS_SS316_007").mkdir()   # gap: never renumber
        name, nnn = allocate_bounds_slot(tmp_path, "johnson_cook", "SS316")
        assert (name, nnn) == ("JCBOUNDS_SS316_008", 8)

    def test_families_count_independently(self, tmp_path):
        (tmp_path / "JCBOUNDS_SS316_003").mkdir()
        name, _ = allocate_bounds_slot(tmp_path, "zerilli_armstrong", "SS316")
        assert name == "ZABOUNDS_SS316_001"


class TestCorridorUnitsAreTheTBoxs:
    """The units the writer states are each property's dyn:hasUnit and kind."""

    @staticmethod
    def _annotations(ontology_manager):
        from dynamat.ontology.generated_shapes import storage_unit_annotations

        def short(iri):
            return str(iri).rsplit("/", 1)[-1]
        return {str(p): tuple(short(x) for x in pair)
                for p, pair in storage_unit_annotations(ontology_manager.graph).items()}

    def test_parameter_corridors(self, ontology_manager):
        from dynamat.models.constitutive.registry import available_models

        tbox = self._annotations(ontology_manager)
        for key in available_models():
            model = get_model(key)
            for name, prop in model.bounds_props.items():
                _local, kind, unit = model.param_map[name]
                expected = (unit.removeprefix("unit:"), kind.removeprefix("qkdv:"))
                assert tbox[DYN + prop.removeprefix("dyn:")] == expected, (key, name)

    def test_derivation_spans(self, ontology_manager):
        from dynamat.models.calibration.bounds.writer import _DERIVATION_RANGES

        tbox = self._annotations(ontology_manager)
        for _axis, prop, kind, unit in _DERIVATION_RANGES:
            expected = (unit.removeprefix("unit:"), kind.removeprefix("qkdv:"))
            assert tbox[DYN + prop] == expected, prop


class TestRoundTrip:
    """write_bounds_derivation → discovery → loader resolution."""

    CORRIDORS = {"A": (560.0, 640.0), "B": (1300.0, 1700.0),
                 "n": (0.65, 0.85), "C": (0.04, 0.08), "m": (0.9, 1.2)}

    def _write(self, root: Path, **overrides) -> Path:
        result = UnboundedFitResult(
            params=dict(TRUE),
            sigma={"A": 20.0, "B": 100.0, "n": 0.05, "C": 0.01, "m": 0.0},
            rms_residual=43.4, n_tests=6, n_effective=1200,
            fixed_params={"m": 1.0}, model_key="johnson_cook",
        )
        kwargs = dict(
            bootstrap_sigma={"A": 17.0, "B": 110.0, "n": 0.054,
                             "C": 0.009, "m": 0.0},
            n_bootstrap=200, bootstrap_seed=0,
            sigma_multiplier=2.0,
            carried_over={"m": f"{DYN}SS316_JCBounds"},
            edot_ref=2000.0, surface_tstar_ref=0.08,
            derivation_ranges={"strain": (0.002, 0.41),
                               "strain_rate": (964.7, 4743.5),
                               "tstar": (0.0, 0.08)},
            window_settings={"stress_drop_fraction": 0.99,
                             "min_stress_threshold": 100.0,
                             "min_strain_threshold": 2e-3},
            test_manifest=[
                {"test_uri": "http://x/T0", "included": True},
                {"test_uri": "http://x/T1", "included": False,
                 "exclusion_reason": "excluded by user"},
            ],
            created_by_uri=f"{DYN}User_Test",
        )
        kwargs.update(overrides)
        return write_bounds_derivation(
            root, "SS316", SS316, get_model("johnson_cook"),
            result, self.CORRIDORS, **kwargs,
        )

    def test_folder_contents(self, tmp_path):
        folder = self._write(tmp_path)
        assert folder.name == "JCBOUNDS_SS316_001"
        assert (folder / "SS316_JCBounds_001_bounds_card.ttl").is_file()
        assert (folder / "JCBOUNDS_SS316_001_derivation_activity.ttl").is_file()
        record = json.loads(
            (folder / "JCBOUNDS_SS316_001_derivation_card.json")
            .read_text(encoding="utf-8"))
        assert record["corridors"]["C"] == [0.04, 0.08]
        assert record["sigma_bootstrap"]["A"] == 17.0
        assert record["window_settings"]["stress_drop_fraction"] == 0.99

    def test_window_settings_on_the_activity(self, tmp_path):
        from rdflib import Graph, Namespace

        dyn = Namespace(DYN)
        folder = self._write(tmp_path, window_settings={
            "stress_drop_fraction": 0.9, "min_stress_threshold": None,
            "min_strain_threshold": 0.03, "equilibrium_gated_start": True})
        g = Graph()
        g.parse(folder / "JCBOUNDS_SS316_001_derivation_activity.ttl", format="turtle")
        cfg = next(g.objects(None, dyn.hasCalibrationConfig))
        assert g.value(cfg, dyn.hasStressDropFraction).toPython() == 0.9
        assert g.value(cfg, dyn.hasMinStrainThreshold).toPython() == 0.03
        assert g.value(cfg, dyn.hasMinStressThreshold) is None
        assert g.value(cfg, dyn.hasEquilibriumGatedStart).toPython() is True

    def test_included_files_are_recorded(self, tmp_path, monkeypatch):
        from rdflib import Graph, URIRef
        from rdflib.namespace import PROV

        from dynamat.config import config
        from dynamat.ontology.payload_checksum import read_used_files

        # A test file node (``_processed_csv``): read_used_files reads test files only.
        file_uri = f"{DYN}DYNML_SS316_0001_SHPBTest_processed_csv"
        # Its specimen out of sight, not the lab's: the copy step keeps the
        # links of a version it cannot judge (test_kept_analyses.py).
        monkeypatch.setattr(config, "resolve_specimen_dir",
                            lambda specimen_id: tmp_path / "specimens" / specimen_id)
        folder = self._write(tmp_path, test_manifest=[
            {"test_uri": "http://x/T0", "included": True, "file_uri": file_uri,
             "file_checksum": "a" * 64, "analysis_uri": "http://x/A0"},
            {"test_uri": "http://x/T1", "included": False, "file_uri": "", "file_checksum": "",
             "analysis_uri": ""},
        ], predecessor_uri=f"{DYN}SS316_JCBounds")
        graph = Graph().parse(folder / "JCBOUNDS_SS316_001_derivation_activity.ttl", format="turtle")
        activity = next(graph.subjects(PROV.used, None))
        assert read_used_files(graph, activity) == {file_uri: "a" * 64}
        # An input is used, an activity informs: the card it started from is the first.
        assert set(graph.objects(activity, PROV.used)) == {
            URIRef(file_uri), URIRef(f"{DYN}SS316_JCBounds")}
        assert set(graph.objects(activity, PROV.wasInformedBy)) == {
            URIRef("http://x/T0"), URIRef("http://x/A0")}

    def test_the_starting_card_is_recorded_with_its_values(self, tmp_path):
        """As a calibration run records its bounds card: a usage with the card's checksum as read."""
        from importlib.resources import files

        from pyshacl import validate
        from rdflib import Graph, URIRef
        from rdflib.namespace import PROV

        from dynamat.ontology.payload_checksum import read_used_files, read_used_values
        from dynamat.ontology.query.bounds_card_index import list_bounds_cards

        self._write(tmp_path)
        [start] = list_bounds_cards([tmp_path], "SS316", SS316)   # as the wizard reads it
        assert start.value_digest
        folder = self._write(tmp_path, predecessor_uri=start.card_uri,
                             predecessor_digest=start.value_digest)
        g = Graph().parse(folder / "JCBOUNDS_SS316_002_derivation_activity.ttl", format="turtle")
        activity = URIRef(f"{DYN}JCBOUNDS_SS316_002_Derivation")
        assert (activity, PROV.used, URIRef(start.card_uri)) in g
        assert read_used_values(g, activity) == {start.card_uri: start.value_digest}
        assert read_used_files(g, activity) == {}          # a card, not a test file
        shapes = Graph().parse(
            files("dynamat.ontology") / "shapes" / "information_object_shapes.ttl", format="turtle")
        conforms, _, text = validate(g, shacl_graph=shapes, inference="none")
        assert conforms, text                               # dyn:UsageShape, dyn:ChecksumShape

    @pytest.mark.parametrize("predecessor, digest", [
        (None, "ab" * 32),                  # no starting card: the checksum is ignored
        (f"{DYN}SS316_JCBounds", None),     # a starting card read without one: the link alone
    ], ids=["no predecessor", "no checksum"])
    def test_no_usage_without_both(self, tmp_path, predecessor, digest):
        from rdflib import Graph, URIRef
        from rdflib.namespace import PROV

        folder = self._write(tmp_path, predecessor_uri=predecessor, predecessor_digest=digest)
        g = Graph().parse(folder / "JCBOUNDS_SS316_001_derivation_activity.ttl", format="turtle")
        activity = URIRef(f"{DYN}JCBOUNDS_SS316_001_Derivation")
        assert (activity, PROV.qualifiedUsage, None) not in g
        expected = {URIRef(predecessor)} if predecessor else set()
        assert set(g.objects(activity, PROV.used)) == expected

    def test_card_carries_the_checksum_of_its_values(self, tmp_path):
        # Stamped by the writer; what discovery computes on reading it.
        from rdflib import Graph, URIRef

        from dynamat.ontology.card_digest import card_value_digest
        from dynamat.ontology.payload_checksum import VALUE_DIGEST, read_checksums
        from dynamat.ontology.query.bounds_card_index import list_bounds_cards

        folder = self._write(tmp_path)
        g = Graph().parse(folder / "SS316_JCBounds_001_bounds_card.ttl", format="turtle")
        card = URIRef(f"{DYN}SS316_JCBounds_001")
        digest = card_value_digest(g, card)
        assert read_checksums(g, card, VALUE_DIGEST) == {digest}
        [summary] = list_bounds_cards([tmp_path], "SS316", SS316)
        assert summary.value_digest == digest

    def test_corridors_are_typed(self, tmp_path):
        from rdflib import Graph, Namespace
        from rdflib.namespace import RDF

        qudt = Namespace("http://qudt.org/schema/qudt/")
        folder = self._write(tmp_path)
        g = Graph()
        g.parse(folder / "SS316_JCBounds_001_bounds_card.ttl", format="turtle")
        corridors = set(g.subjects(qudt.lowerBound, None))
        assert len(corridors) == len(self.CORRIDORS) + 3
        assert corridors == set(
            g.subjects(RDF.type, Namespace(DYN).BoundsQuantityValue)
        )
        assert not any(
            (node, RDF.type, qudt.QuantityValue) in g for node in corridors
        )

    def test_every_corridor_states_its_storage_unit(self, tmp_path, ontology_manager):
        from pyshacl import validate
        from rdflib import Graph, Namespace

        from dynamat.ontology.generated_shapes import build_unit_conformance_shapes

        qudt = Namespace("http://qudt.org/schema/qudt/")
        folder = self._write(tmp_path)
        g = Graph()
        g.parse(folder / "SS316_JCBounds_001_bounds_card.ttl", format="turtle")
        corridors = set(g.subjects(qudt.lowerBound, None))
        assert all(g.value(n, qudt.unit) and g.value(n, qudt.hasQuantityKind) for n in corridors)
        conforms, _, text = validate(
            g, shacl_graph=build_unit_conformance_shapes(ontology_manager.graph),
            inference="none", advanced=True)
        assert conforms, text

    def test_value_roles(self, tmp_path):
        # The search corridors and the reference strain rate specify the
        # box later calibrations search in; the derivation spans are
        # determined from the data.
        from rdflib import Graph, Namespace
        from rdflib.namespace import RDF

        dyn = Namespace(DYN)
        folder = self._write(tmp_path)
        g = Graph()
        g.parse(folder / "SS316_JCBounds_001_bounds_card.ttl", format="turtle")
        spans = {node for prop in ("hasDerivationStrainRange", "hasDerivationStrainRateRange",
                                   "hasDerivationTstarRange")
                 for node in g.objects(None, dyn[prop])}
        assert len(spans) == 3
        assert spans == set(g.subjects(RDF.type, dyn.DeterminedValue))
        specified = set(g.subjects(RDF.type, dyn.SpecifiedValue))
        assert len(specified) == len(self.CORRIDORS) + 1
        assert next(g.objects(None, dyn.hasReferenceStrainRate)) in specified

    def test_none_valued_axes_are_omitted_not_fatal(self, tmp_path):
        # The GUI export page assembles derivation_ranges with a key per
        # axis and None for axes the dataset gave no evidence on (e.g.
        # exporting without a dataset attached).  The JSON record must
        # skip those like the card-TTL section does — a None value used
        # to crash the write (list(None)) after the corridors had
        # already passed validation.
        folder = self._write(
            tmp_path,
            derivation_ranges={"strain": None,
                               "strain_rate": (964.7, 4743.5),
                               "tstar": None},
        )
        record = json.loads(
            (folder / "JCBOUNDS_SS316_001_derivation_card.json")
            .read_text(encoding="utf-8"))
        assert record["derivation_ranges"] == {
            "strain_rate": [964.7, 4743.5],
        }

    def test_discovery_reads_it_back(self, tmp_path):
        self._write(tmp_path)
        from dynamat.ontology.query.bounds_card_index import (
            resolve_active_card,
        )
        card = resolve_active_card([tmp_path], "SS316", SS316, "johnson_cook")
        assert card is not None
        assert card.card_uri == f"{DYN}SS316_JCBounds_001"
        assert card.edot_ref == pytest.approx(2000.0)
        assert card.surface_tstar_ref == pytest.approx(0.08)
        assert card.provenance_flags == {"m": "carried_over"}
        assert card.derivation_ranges["strain_rate"] == (
            pytest.approx(964.7), pytest.approx(4743.5))
        assert card.generated_by == f"{DYN}JCBOUNDS_SS316_001_Derivation"

    def test_loader_resolves_it(self, tmp_path, monkeypatch):
        self._write(tmp_path)
        from dynamat import config as config_mod
        from dynamat.ontology.query.calibration_experiment_loader import (
            CalibrationExperimentLoader,
        )
        loader = CalibrationExperimentLoader.__new__(
            CalibrationExperimentLoader)
        loader._folder_cards = {}

        class _NS:
            @staticmethod
            def extract_local_name(uri):
                return str(uri).rsplit("#", 1)[-1]

        loader.ns = _NS()
        monkeypatch.setattr(
            config_mod.config, "calibration_roots", lambda: (tmp_path,))
        pb = loader._resolve_folder_card(
            SS316, get_model("johnson_cook"), "SS316")
        assert pb is not None
        assert pb.source_uri == f"{DYN}SS316_JCBounds_001"
        for name, rng in self.CORRIDORS.items():
            assert pb[name] == rng
        assert loader._extract_reference_strain_rate(
            pb.source_uri) == pytest.approx(2000.0)

    def test_second_write_allocates_002_and_supersede_flips_active(
        self, tmp_path,
    ):
        first = self._write(tmp_path)
        second = self._write(tmp_path)
        assert second.name == "JCBOUNDS_SS316_002"
        mark_superseded(first, f"{DYN}SS316_JCBounds_002")
        from dynamat.ontology.query.bounds_card_index import (
            list_bounds_cards, resolve_active_card,
        )
        assert len(list_bounds_cards([tmp_path], "SS316", SS316)) == 2
        active = resolve_active_card(
            [tmp_path], "SS316", SS316, "johnson_cook")
        assert active.card_uri == f"{DYN}SS316_JCBounds_002"

    def test_missing_creator_rejected_before_disk(self, tmp_path):
        # The card and the activity record who derived them (H8).
        with pytest.raises(ValueError, match="created_by_uri"):
            self._write(tmp_path, created_by_uri=None)
        assert not (tmp_path / "SS316").exists()

    def test_card_and_activity_carry_stamps_and_operator(self, tmp_path):
        from rdflib import Graph, URIRef

        folder = self._write(tmp_path)
        user = URIRef(f"{DYN}User_Test")
        card_g = Graph().parse(folder / "SS316_JCBounds_001_bounds_card.ttl")
        act_g = Graph().parse(folder / "JCBOUNDS_SS316_001_derivation_activity.ttl")
        card = URIRef(f"{DYN}SS316_JCBounds_001")
        act = URIRef(f"{DYN}JCBOUNDS_SS316_001_Derivation")
        for g, node in ((card_g, card), (act_g, act)):
            assert list(g.objects(node, URIRef(f"{DYN}hasCreatedBy"))) == [user]
            assert len(list(g.objects(node, URIRef(f"{DYN}hasCreatedDate")))) == 1
            assert len(list(g.objects(node, URIRef(f"{DYN}hasAppVersion")))) == 1
        assert list(act_g.objects(act, URIRef(f"{DYN}hasUser"))) == [user]
        assert list(card_g.objects(card, URIRef(f"{DYN}hasUser"))) == []

    @pytest.mark.parametrize("uncommitted", [False, True])
    def test_activity_names_the_code_it_ran_with(self, tmp_path, pin_code, uncommitted):
        from rdflib import Graph, Literal, URIRef
        from rdflib.namespace import XSD

        from dynamat.code_version import CodeState

        commit = "0123456789abcdef0123456789abcdef01234567"
        pin_code(CodeState(commit, uncommitted=uncommitted))
        folder = self._write(tmp_path)
        card_g = Graph().parse(folder / "SS316_JCBounds_001_bounds_card.ttl")
        act_g = Graph().parse(folder / "JCBOUNDS_SS316_001_derivation_activity.ttl")
        act = URIRef(f"{DYN}JCBOUNDS_SS316_001_Derivation")
        # Typed xsd:string, as the shape's sh:datatype requires.
        assert act_g.value(act, URIRef(f"{DYN}hasAppCommit")) == Literal(
            commit, datatype=XSD.string)
        assert list(act_g.objects(act, URIRef(f"{DYN}hasSoftware"))) == [
            URIRef(f"{DYN}DynaMat_Platform")]
        flag = act_g.value(act, URIRef(f"{DYN}hasUncommittedChanges"))
        assert (flag is not None and flag.toPython()) is uncommitted
        # The card is not a computation: no code stamps on it.
        assert list(card_g.triples((None, URIRef(f"{DYN}hasAppCommit"), None))) == []

    def test_partial_corridors_rejected_before_disk(self, tmp_path):
        partial = {k: v for k, v in self.CORRIDORS.items() if k != "m"}
        result = UnboundedFitResult(params=dict(TRUE), sigma={},
                                    model_key="johnson_cook")
        with pytest.raises(ValueError, match="missing parameter 'm'"):
            write_bounds_derivation(
                tmp_path, "SS316", SS316, get_model("johnson_cook"),
                result, partial, created_by_uri=f"{DYN}User_Test")
        assert not (tmp_path / "SS316").exists()

    def test_inverted_corridor_rejected(self, tmp_path):
        bad = dict(self.CORRIDORS, C=(0.08, 0.04))
        result = UnboundedFitResult(params=dict(TRUE), sigma={},
                                    model_key="johnson_cook")
        with pytest.raises(ValueError, match="inverted"):
            write_bounds_derivation(
                tmp_path, "SS316", SS316, get_model("johnson_cook"),
                result, bad, created_by_uri=f"{DYN}User_Test")
