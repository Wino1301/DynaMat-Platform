"""Unit tests for dynamat.ontology.query.calibration_experiment_loader.

Targets the pure-logic surface — dataclass contracts, the static
``detect_loading_window`` numpy helper, the ``_OPS`` comparison
dispatch, ``_resolve_uri`` URI delegation, and ``_apply_quality_gate``
gate evaluation (with DQV query helpers monkeypatched to isolated stubs).

The SPARQL- and filesystem-driven methods (``load``, ``_discover_tests``,
``_get_material_properties``, ``_load_csv``, etc.) need full ontology
graphs + processed CSV fixtures and belong in a future integration pass.
They are deliberately not exercised here — with two exceptions that run
against the session ``ontology_manager`` fixture (real graph, no specimen
files needed): ``_extract_reference_strain_rate`` (bounds-card
``dyn:hasReferenceStrainRate`` round-trip) and the P3b crystal-aware
Zerilli-Armstrong bounds resolution (``_resolve_model`` /
``_query_crystal_structure`` / ``_extract_bounds`` / ``_resolve_za_bounds``
— the FCC fallback gate, with a synthetic FCC material minted into an
isolated graph copy since the real materials live in the data dir).

Validates that:
- ``TestData``, ``TestManifestEntry``, ``ParameterBounds``, and
  ``CalibrationDataset`` construct with sane defaults and per-instance
  factory lists/dicts (no shared-mutable trap).
- ``_OPS`` provides exactly the documented 5 comparison operators with
  the correct semantics.
- ``_resolve_uri`` delegates to ``NamespaceManager.resolve_prefixed_uri``
  and returns a string.
- ``detect_loading_window`` follows the documented contract: start at
  first non-negative time index, end at the last sample at or above the
  threshold, falls back to full range on edge cases.
- ``_apply_quality_gate`` short-circuits on empty criteria, normalizes
  full URIs to prefixed form, fires the "no trust card" path when
  criteria exist but DQV is empty, evaluates measurement + annotation
  gates correctly, and raises on unsupported operators.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import PROV

from dynamat.models.constitutive import ParameterBounds
from dynamat.ontology import payload_checksum as PC
from dynamat.ontology.core import NamespaceManager
# Aliased imports — source classes start with ``Test`` referring to SHPB
# physical tests, but pytest tries to collect anything named ``Test*`` as
# a test class. Aliasing dodges the PytestCollectionWarning cleanly.
from dynamat.ontology.query.calibration_experiment_loader import (
    _MIN_EQUILIBRIUM_GATED_POINTS,
    CalibrationDataset,
    CalibrationExperimentLoader,
    TestData as SHPBTestData,
    TestManifestEntry as SHPBTestManifestEntry,
    resolve_surface_tstar_ref,
)


# ============================================================================
# Stub OntologyManager — loader only needs sparql + ns + loader.graph attrs
# ============================================================================

class StubLoader:
    def __init__(self, graph: Graph):
        self.graph = graph


class StubOM:
    """Minimal OntologyManager stand-in for pure-logic tests."""

    def __init__(self):
        self.graph = Graph()
        self.namespace_manager = NamespaceManager(graph=self.graph)
        self.namespace_manager.setup_graph_namespaces(self.graph)
        # sparql_executor is needed by __init__ but the pure-logic tests
        # never reach a SPARQL call. Stub it as None; tests that monkeypatch
        # _get_quality_measurements / _get_quality_annotations bypass it.
        self.sparql_executor = None
        self.loader = StubLoader(self.graph)


@pytest.fixture
def loader() -> CalibrationExperimentLoader:
    return CalibrationExperimentLoader(StubOM())


# ============================================================================
# resolve_settings
# ============================================================================

class TestResolveSettings:
    """Requests that load the same data resolve to equal settings."""

    resolve = staticmethod(CalibrationExperimentLoader.resolve_settings)

    def test_unset_is_the_load_default(self):
        explicit = self.resolve(
            "http://x/M", stress_drop_fraction=0.80, min_stress_threshold=0.0,
            min_strain_threshold=0.0, equilibrium_gated_start=False,
            batch_uris=[], quality_measurement_criteria={},
            quality_assessment_criteria={},
        )
        assert self.resolve("http://x/M") == explicit

    def test_batch_order_does_not_count(self):
        assert (self.resolve("http://x/M", batch_uris=["b", "a"])
                == self.resolve("http://x/M", batch_uris=["a", "b"]))

    @pytest.mark.parametrize("changed", [
        {"stress_drop_fraction": 0.9}, {"min_stress_threshold": 100.0},
        {"min_strain_threshold": 0.03}, {"equilibrium_gated_start": True},
        {"batch_uris": ["a"]}, {"quality_measurement_criteria": {"m": (">=", 0.8)}},
        {"quality_assessment_criteria": {"a": True}},
    ])
    def test_each_setting_counts(self, changed):
        before, after = self.resolve("http://x/M"), self.resolve("http://x/M", **changed)
        assert [k for k in before if before[k] != after[k]] == list(changed)


# ============================================================================
# Dataclass contracts
# ============================================================================

class TestTestData:

    def _make_minimal(self) -> SHPBTestData:
        arr = np.array([0.0, 1.0])
        return SHPBTestData(
            test_uri="http://x/test", specimen_uri="http://x/spec",
            test_id="T1", specimen_id="S1",
            time=arr, stress=arr, strain=arr, strain_rate=arr,
            T_star=arr, w_point=arr,
        )

    def test_construction_required_fields(self):
        td = self._make_minimal()
        assert td.test_id == "T1"
        assert td.specimen_id == "S1"

    def test_window_indices_default_zero(self):
        td = self._make_minimal()
        assert td.loading_start == 0
        assert td.loading_end == 0
        assert td.assessment_start == 0
        assert td.assessment_end == 0

    def test_w_test_defaults_one(self):
        td = self._make_minimal()
        assert td.w_test == 1.0

    def test_optional_dqv_defaults_none(self):
        td = self._make_minimal()
        assert td.dqv_metrics is None

    def test_energy_balance_scaffolding_is_gone(self):
        """W_spec / E_bal / specimen_volume_m3 were removed 2026-08-05.

        The four-loss design's energy-anchor term never shipped (the
        trainer converged on the five-loss stack) and E_bal was a
        hardcoded 1.0 never wired to the real conservation metric —
        the fields were parked scaffolding.  The SHPB conservation
        pipeline's E_bal / W_spec (stage_5_conservation) is a
        different subsystem and untouched.
        """
        td = self._make_minimal()
        assert not hasattr(td, "W_spec")
        assert not hasattr(td, "E_bal")
        assert not hasattr(td, "specimen_volume_m3")


class TestAssessmentMask:
    """``TestData.assessment_mask`` — the shared per-test window rule.

    One definition of "which points describe this test", so every
    consumer that reduces a per-point array to a per-test scalar agrees.
    Regression: the training-card writers averaged strain rate over the
    *whole* record (baseline + elastic ramp + ring-down, where the rate
    is ~0), understating every SS316 test by 1.7-2.7x versus the
    assessment CSV.

    The rule is the **training window** (``w_point > 0``): a model is
    scored over exactly the points it was fitted on.  The DQV science
    window (``assessment_start`` / ``assessment_end``) drove this mask
    until 2026-07-31 and is now metadata only — it is independently
    authored from the calibration's ``stress_drop_fraction`` and admitted
    post-peak points that inflated per-test error (SS316 test 0041:
    RMSE 63.3 on the science window vs 9.5 on the trained points).
    """

    def _make(self, n=10, a_start=0, a_end=0, w=None) -> SHPBTestData:
        arr = np.arange(float(n))
        w_point = np.ones(n) if w is None else np.asarray(w, dtype=float)
        return SHPBTestData(
            test_uri="http://x/t", specimen_uri="http://x/s",
            test_id="T1", specimen_id="S1",
            time=arr, stress=arr, strain=arr, strain_rate=arr,
            T_star=arr, w_point=w_point,
            assessment_start=a_start, assessment_end=a_end,
        )

    def test_tier1_is_the_training_window(self):
        w = [0, 0, 1, 1, 1, 0]
        td = self._make(n=6, a_start=0, a_end=0, w=w)
        assert list(np.flatnonzero(td.assessment_mask)) == [2, 3, 4]

    def test_tier2_falls_back_to_all_points(self):
        td = self._make(n=4, a_start=0, a_end=0, w=[0, 0, 0, 0])
        assert td.assessment_mask.all()

    def test_training_window_wins_over_science_window(self):
        """The DQV science window no longer selects scored points.

        Pins the 2026-07-31 decision.  A narrower science window used to
        win here; admitting it let post-peak points into per-test metrics
        for roughly half the SS316 campaign.
        """
        td = self._make(n=8, a_start=3, a_end=4, w=[1] * 8)
        assert td.assessment_mask.all()

    def test_science_window_cannot_widen_past_the_training_window(self):
        """A science window reaching past ``w_point`` is ignored.

        The post-peak leak in concrete form: the science window runs to
        index 7, the trained span ends at 4.  Only the trained points may
        be scored.
        """
        td = self._make(n=8, a_start=1, a_end=7, w=[0, 1, 1, 1, 1, 0, 0, 0])
        assert list(np.flatnonzero(td.assessment_mask)) == [1, 2, 3, 4]

    def test_mask_is_boolean_and_aligned(self):
        td = self._make(n=7, a_start=1, a_end=3)
        mask = td.assessment_mask
        assert mask.dtype == bool
        assert mask.shape == (7,)

    def test_reducing_over_mask_excludes_zero_rate_tail(self):
        """The behaviour the writers depend on: tails are excluded."""
        n = 100
        arr = np.zeros(n)
        arr[40:60] = 2000.0          # plastic window
        td = SHPBTestData(
            test_uri="http://x/t", specimen_uri="http://x/s",
            test_id="T1", specimen_id="S1",
            time=np.arange(float(n)), stress=arr, strain=arr,
            strain_rate=arr, T_star=arr, w_point=(arr > 0).astype(float),
            assessment_start=40, assessment_end=59,
        )
        masked = float(np.mean(np.abs(td.strain_rate[td.assessment_mask])))
        unmasked = float(np.mean(np.abs(td.strain_rate)))
        assert masked == pytest.approx(2000.0)
        assert unmasked == pytest.approx(400.0)  # diluted 5x by the tails


class TestTestManifestEntry:

    def test_included_record(self):
        m = SHPBTestManifestEntry(
            test_uri="http://x", specimen_uri="http://y",
            test_id="T1", specimen_id="S1", included=True,
        )
        assert m.included is True
        assert m.exclusion_reason is None

    def test_excluded_record_with_reason(self):
        m = SHPBTestManifestEntry(
            test_uri="http://x", specimen_uri="http://y",
            test_id="T1", specimen_id="S1", included=False,
            exclusion_reason="failed DQV gate",
        )
        assert m.included is False
        assert m.exclusion_reason == "failed DQV gate"

    def test_defaults(self):
        m = SHPBTestManifestEntry(
            test_uri="http://x", specimen_uri="http://y",
            test_id="T1", specimen_id="S1", included=True,
        )
        assert m.dqv_metrics is None
        assert m.n_points == 0
        assert m.strain_rate_mean == 0.0
        assert m.excluded_by_user is False


def _jc_bounds(**kw) -> ParameterBounds:
    """Build a JC-shaped ParameterBounds for dataset fixtures."""
    defaults = {"A": (0, 1), "B": (0, 1), "n": (0, 1), "C": (0, 1), "m": (0, 1)}
    return ParameterBounds(bounds=defaults, **kw)


class TestParameterBoundsContract:
    """The dict-backed corridor returned by the loader (replaces JCBounds)."""

    def test_item_access(self):
        b = ParameterBounds(bounds={
            "A": (100.0, 500.0), "B": (50.0, 1500.0), "n": (0.1, 0.9),
            "C": (0.001, 0.1), "m": (0.5, 2.0),
        })
        assert b["A"] == (100.0, 500.0)
        assert b["m"] == (0.5, 2.0)

    def test_defaults_level_one_class_fallback(self):
        b = _jc_bounds()
        assert b.source_uri == ""
        assert b.level == 1

    def test_level_two_target_material(self):
        b = _jc_bounds(source_uri="dyn:A356_JCBounds", level=2)
        assert b.level == 2
        assert b.source_uri == "dyn:A356_JCBounds"


class TestCalibrationDataset:

    def _make_minimal(self) -> CalibrationDataset:
        bounds = _jc_bounds()
        return CalibrationDataset(
            material_uri="dyn:A356", material_name="A356",
            tests=[], manifest=[],
            density=2700.0, specific_heat=896.0,
            melting_point=933.0, T_room=293.0,
            jc_bounds=bounds,
        )

    def test_construction_required(self):
        ds = self._make_minimal()
        assert ds.material_uri == "dyn:A356"
        assert ds.density == 2700.0

    def test_model_defaults_johnson_cook(self):
        # The resolved-model carrier defaults to Johnson-Cook for back-compat
        # (load() overrides it with the family-resolved model).
        from dynamat.models.constitutive import JOHNSON_COOK
        assert self._make_minimal().model is JOHNSON_COOK

    def test_edot_ref_defaults_one(self):
        """Quasi-static convention (1.0 /s) when no bounds-card
        ``dyn:hasReferenceStrainRate`` annotation overrides it."""
        ds = self._make_minimal()
        assert ds.edot_ref == 1.0

    def test_surface_tstar_ref_defaults_none(self):
        """No card recommendation unless the card declares
        ``dyn:hasSurfaceTstarRef``."""
        assert self._make_minimal().surface_tstar_ref is None

    def test_elastic_modulus_optional(self):
        ds = self._make_minimal()
        assert ds.elastic_modulus is None

    def test_normalization_ranges_defaults(self):
        ds = self._make_minimal()
        assert ds.strain_range == (0.0, 1.0)
        assert ds.strain_rate_range == (1.0, 1.0)
        assert ds.T_star_range == (0.0, 1.0)

    def test_criteria_default_none(self):
        ds = self._make_minimal()
        assert ds.quality_measurement_criteria is None
        assert ds.quality_assessment_criteria is None


# ============================================================================
# CalibrationDataset.with_exclusions — manual test exclusion
# ============================================================================

class TestWithExclusions:
    """Manual exclusion applied by the wizard's Include checkboxes.

    The contract that matters downstream: excluded tests leave
    ``tests`` entirely, the normalisation ranges follow the survivors
    (they scale the network's inputs, so a range spanning a dropped
    test would normalise against unseen data), and the source dataset
    is never mutated — the GUI re-derives from it on every toggle, so
    a mutation would make re-checking a test impossible.
    """

    def _test(self, uri: str, rate: float, strain_hi: float) -> SHPBTestData:
        """One synthetic test whose window spans a known strain / rate."""
        n = 10
        w = np.ones(n)
        return SHPBTestData(
            test_uri=uri, specimen_uri=uri + "/spec",
            test_id=uri.rsplit("/", 1)[-1], specimen_id="S",
            time=np.linspace(0.0, 1.0, n),
            stress=np.full(n, 100.0),
            strain=np.linspace(0.0, strain_hi, n),
            strain_rate=np.full(n, rate),
            T_star=np.full(n, 0.1),
            w_point=w,
        )

    def _entry(self, uri: str, included: bool = True) -> SHPBTestManifestEntry:
        return SHPBTestManifestEntry(
            test_uri=uri, specimen_uri=uri + "/spec",
            test_id=uri.rsplit("/", 1)[-1], specimen_id="S",
            included=included,
        )

    def _dataset(self) -> CalibrationDataset:
        """Two included tests plus one the gate already rejected."""
        tests = [
            self._test("http://x/T1", rate=100.0, strain_hi=0.2),
            self._test("http://x/T2", rate=2000.0, strain_hi=0.5),
        ]
        manifest = [
            self._entry("http://x/T1"),
            self._entry("http://x/T2"),
            SHPBTestManifestEntry(
                test_uri="http://x/T3", specimen_uri="http://x/T3/spec",
                test_id="T3", specimen_id="S", included=False,
                exclusion_reason="failed DQV gate",
            ),
        ]
        return CalibrationDataset(
            material_uri="dyn:A356", material_name="A356",
            tests=tests, manifest=manifest,
            density=2700.0, specific_heat=896.0,
            melting_point=933.0, T_room=293.0,
            jc_bounds=_jc_bounds(),
            strain_range=(0.0, 0.5),
            strain_rate_range=(100.0, 2000.0),
            T_star_range=(0.1, 0.1),
        )

    def test_drops_the_named_test(self):
        ds = self._dataset().with_exclusions(["http://x/T2"])
        assert [t.test_uri for t in ds.tests] == ["http://x/T1"]

    def test_manifest_entry_flagged_as_user_excluded(self):
        ds = self._dataset().with_exclusions(["http://x/T2"])
        entry = next(e for e in ds.manifest if e.test_uri == "http://x/T2")
        assert entry.included is False
        assert entry.excluded_by_user is True
        assert entry.exclusion_reason == "excluded by user"

    def test_gate_exclusion_reason_is_not_overwritten(self):
        """A gate rejection keeps its own reason even if listed."""
        ds = self._dataset().with_exclusions(["http://x/T3"])
        entry = next(e for e in ds.manifest if e.test_uri == "http://x/T3")
        assert entry.excluded_by_user is False
        assert entry.exclusion_reason == "failed DQV gate"

    def test_normalisation_ranges_follow_survivors(self):
        """The dropped test's strain / rate span must leave the ranges."""
        ds = self._dataset().with_exclusions(["http://x/T2"])
        assert ds.strain_range == pytest.approx((0.0, 0.2))
        assert ds.strain_rate_range == pytest.approx((100.0, 100.0))

    def test_source_dataset_is_not_mutated(self):
        src = self._dataset()
        src.with_exclusions(["http://x/T2"])
        assert len(src.tests) == 2
        assert src.strain_range == (0.0, 0.5)
        assert all(not e.excluded_by_user for e in src.manifest)

    def test_remembers_what_was_loaded(self):
        src = self._dataset()
        assert src.as_loaded is src
        once = src.with_exclusions(["http://x/T1"])
        assert once.as_loaded is src
        assert once.with_exclusions(["http://x/T2"]).as_loaded is src

    def test_rebind_reaches_the_load_behind_it(self, monkeypatch):
        """Re-checking a test after a model change must keep the new model."""
        from types import SimpleNamespace
        loader = CalibrationExperimentLoader.__new__(CalibrationExperimentLoader)
        model = SimpleNamespace(key="za_fcc", family="zerilli_armstrong")
        bounds = ParameterBounds(bounds={}, source_uri="http://x/card")
        for name, value in {
            "_resolve_uri": "http://x/SS316", "_resolve_model": model,
            "_resolve_bounds": bounds, "_extract_reference_strain_rate": 0.5,
            "_extract_surface_tstar_ref": 0.06,
        }.items():
            monkeypatch.setattr(loader, name, lambda *a, _v=value, **k: _v)

        thinned = self._dataset().with_exclusions(["http://x/T2"])
        loader.rebind_model(thinned, "zerilli_armstrong")
        for ds in (thinned, thinned.as_loaded.with_exclusions([])):
            assert (ds.model, ds.jc_bounds) == (model, bounds)
            assert (ds.edot_ref, ds.surface_tstar_ref) == (0.5, 0.06)
        assert len(thinned.tests) == 1 and len(thinned.as_loaded.tests) == 2

    def test_manifest_order_and_length_preserved(self):
        """GUI tables index rows against manifest order — it must hold."""
        src = self._dataset()
        ds = src.with_exclusions(["http://x/T1"])
        assert [e.test_uri for e in ds.manifest] == [
            e.test_uri for e in src.manifest
        ]

    def test_empty_and_none_are_no_ops(self):
        src = self._dataset()
        for arg in (None, [], ()):
            ds = src.with_exclusions(arg)
            assert len(ds.tests) == 2
            assert ds.strain_range == src.strain_range

    def test_unknown_uri_is_ignored(self):
        """A stale exclusion list must not fail the load."""
        ds = self._dataset().with_exclusions(["http://x/NOPE"])
        assert len(ds.tests) == 2

    def test_excluding_everything_yields_default_ranges(self):
        ds = self._dataset().with_exclusions(["http://x/T1", "http://x/T2"])
        assert ds.tests == []
        assert ds.strain_range == (0.0, 1.0)
        assert ds.strain_rate_range == (1.0, 1.0)
        assert ds.T_star_range == (0.0, 1.0)

    def test_carries_unrelated_fields_through(self):
        src = self._dataset()
        ds = src.with_exclusions(["http://x/T1"])
        assert ds.material_uri == src.material_uri
        assert ds.jc_bounds is src.jc_bounds
        assert ds.model is src.model
        assert ds.density == src.density

    def test_manifest_records_carry_the_user_flag(self):
        """The flag must reach training_card.json, not just the table."""
        ds = self._dataset().with_exclusions(["http://x/T2"])
        rec = next(r for r in ds.manifest_records() if r["test_id"] == "T2")
        assert rec["excluded_by_user"] is True
        assert rec["exclusion_reason"] == "excluded by user"

    def test_matches_a_fresh_load_of_the_same_test_set(self):
        """Exclusion must be indistinguishable from never loading the test.

        The wizard applies exclusions post-load while the headless path
        may simply discover fewer tests; if the two disagreed on the
        normalisation ranges, the same nominal run would train two
        different networks.
        """
        excluded = self._dataset().with_exclusions(["http://x/T2"])
        fresh = CalibrationDataset(
            material_uri="dyn:A356", material_name="A356",
            tests=[self._test("http://x/T1", rate=100.0, strain_hi=0.2)],
            manifest=[self._entry("http://x/T1")],
            density=2700.0, specific_heat=896.0,
            melting_point=933.0, T_room=293.0,
            jc_bounds=_jc_bounds(),
        )
        from dynamat.ontology.query.calibration_experiment_loader import (
            _compute_normalisation_ranges,
        )
        assert (
            excluded.strain_range,
            excluded.strain_rate_range,
            excluded.T_star_range,
        ) == _compute_normalisation_ranges(fresh.tests)


# ============================================================================
# _OPS — comparison operator dispatch
# ============================================================================

class TestOps:

    def test_keys_exact_five(self):
        assert set(CalibrationExperimentLoader._OPS) == {">=", "<=", ">", "<", "=="}

    def test_ge(self):
        op = CalibrationExperimentLoader._OPS[">="]
        assert op(1.0, 1.0) is True
        assert op(1.5, 1.0) is True
        assert op(0.5, 1.0) is False

    def test_le(self):
        op = CalibrationExperimentLoader._OPS["<="]
        assert op(1.0, 1.0) is True
        assert op(0.5, 1.0) is True
        assert op(1.5, 1.0) is False

    def test_gt(self):
        op = CalibrationExperimentLoader._OPS[">"]
        assert op(1.5, 1.0) is True
        assert op(1.0, 1.0) is False

    def test_lt(self):
        op = CalibrationExperimentLoader._OPS["<"]
        assert op(0.5, 1.0) is True
        assert op(1.0, 1.0) is False

    def test_eq(self):
        op = CalibrationExperimentLoader._OPS["=="]
        assert op(1.0, 1.0) is True
        assert op(1.0, 1.1) is False


# ============================================================================
# _resolve_uri — delegates to NamespaceManager
# ============================================================================

class TestResolveUri:

    def test_prefixed_form(self, loader):
        result = loader._resolve_uri("dyn:Specimen")
        assert result == "https://dynamat.utep.edu/ontology#Specimen"

    def test_full_uri_passthrough(self, loader):
        result = loader._resolve_uri("http://example.org/foo")
        assert result == "http://example.org/foo"

    def test_returns_string_not_uriref(self, loader):
        """``_resolve_uri`` casts to ``str`` so callers don't have to."""
        result = loader._resolve_uri("dyn:Specimen")
        assert isinstance(result, str)


# ============================================================================
# detect_loading_window — pure numpy logic
# ============================================================================

class TestEquilibriumGatedStart:
    """``_equilibrium_gated_start`` — the opt-in window-start policy.

    The detected loading start is not an equilibrium criterion; the DQV
    science-window start is.  How much strain elapses before equilibrium
    scales with rate, so a flat start admits pre-equilibrium points
    *preferentially from the fast tests*, where 1-wave stress under-reads.
    On the 24-test AM SS316 campaign the science window opens at
    eps = 0.006 at 559 /s and eps = 0.075 at 2650 /s,
    ``corr(rate, start strain) = +0.73`` — a rate-correlated bias in the
    exact quantity the network's rate branch has to learn.

    Only the start moves.  The science window's *end* was rejected on
    2026-07-31 for admitting post-peak points; see
    :class:`TestAssessmentMask`.
    """

    # ``staticmethod`` wrapper: a bare function assigned to a class
    # attribute would rebind as a method and pass ``self`` as ``i_start``.
    _CALL = staticmethod(CalibrationExperimentLoader._equilibrium_gated_start)

    def test_no_trust_card_leaves_start_untouched(self):
        """A test with no science window is unaffected by the flag."""
        assert self._CALL(10, 20_000, None, "T1") == 10

    def test_start_moves_to_science_window_start(self):
        assert self._CALL(10, 20_000, (4_000, 18_000), "T1") == 4_000

    def test_end_is_never_consulted(self):
        """The science window's end must not narrow the window.

        Its end runs past peak into softening — the whole reason the
        assessment mask stopped using it.  Passing an end far short of
        ``i_end`` must not change the returned start.
        """
        assert self._CALL(10, 20_000, (4_000, 5_000), "T1") == 4_000

    def test_gate_may_only_narrow(self):
        """A science start *earlier* than the loading start is ignored.

        The loading window already excludes pre-trigger samples; the gate
        is a narrowing policy, never a widening one.
        """
        assert self._CALL(500, 20_000, (10, 18_000), "T1") == 500

    def test_too_few_points_falls_back_and_warns(self, caplog):
        """A test too short to survive the gate degrades, never drops."""
        with caplog.at_level(logging.WARNING):
            got = self._CALL(10, 1_000, (900, 990), "T_SHORT")
        assert got == 10
        assert "T_SHORT" in caplog.text
        assert "keeping the detected loading start" in caplog.text

    def test_floor_boundary_is_inclusive(self):
        """Exactly ``_MIN_EQUILIBRIUM_GATED_POINTS`` survivors is accepted."""
        i_end = 20_000
        gated = i_end - _MIN_EQUILIBRIUM_GATED_POINTS + 1
        assert self._CALL(10, i_end, (gated, i_end), "T1") == gated
        assert self._CALL(10, i_end, (gated + 1, i_end), "T1") == 10


class TestDetectLoadingWindow:

    def test_empty_stress_returns_zero_zero(self):
        result = CalibrationExperimentLoader.detect_loading_window(
            np.array([]), np.array([])
        )
        assert result == (0, 0)

    def test_start_at_first_nonneg_time(self):
        """Negative-time samples (pre-trigger) are excluded from start."""
        time = np.array([-0.3, -0.1, 0.0, 0.1, 0.2, 0.3])
        stress = np.array([10.0, 20.0, 30.0, 40.0, 30.0, 10.0])
        # All-positive after peak — end is fallback (n-1 = 5)
        result = CalibrationExperimentLoader.detect_loading_window(
            stress, time, stress_drop_fraction=0.05,
        )
        # Start = index 2 (first time >= 0)
        assert result[0] == 2

    def test_start_zero_when_all_positive_time(self):
        time = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        stress = np.array([10.0, 20.0, 30.0, 25.0, 20.0])
        result = CalibrationExperimentLoader.detect_loading_window(
            stress, time, stress_drop_fraction=0.95,
        )
        assert result[0] == 0

    def test_end_at_stress_drop(self):
        """End is the last sample at or above the threshold."""
        time = np.linspace(0, 1.0, 11)
        # Peak at idx 5 (value 100); drops below 80% (=80) at idx 8 (=70)
        stress = np.array([10, 30, 50, 70, 90, 100, 95, 85, 70, 50, 30],
                          dtype=float)
        result = CalibrationExperimentLoader.detect_loading_window(
            stress, time, stress_drop_fraction=0.80,
        )
        # End = idx 7 (=85), the last one at or above 80
        assert result == (0, 7)

    def test_a_dip_inside_the_pulse_is_kept(self):
        """An early peak, a dip under the threshold, then a plateau over it.

        The shape of the Ti Grade 5 shots 0044-0047: the window has to reach
        the final drop, not stop at the dip.
        """
        stress = np.array([0, 60, 100, 79, 78, 85, 93, 94, 92, 70, 40], dtype=float)
        time = np.linspace(0, 1.0, len(stress))
        for fraction, end in ((0.90, 8), (0.80, 8), (0.75, 8), (0.65, 9)):
            assert CalibrationExperimentLoader.detect_loading_window(
                stress, time, stress_drop_fraction=fraction,
            ) == (0, end)

    def test_end_fallback_to_n_minus_1_when_no_drop(self):
        """Stress never drops below threshold → end is final index."""
        time = np.linspace(0, 1.0, 5)
        # Stress only rises
        stress = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        result = CalibrationExperimentLoader.detect_loading_window(
            stress, time, stress_drop_fraction=0.80,
        )
        assert result == (0, 4)

    def test_end_never_less_than_peak_index(self):
        """The peak itself is over any threshold, so the end can't be before it."""
        time = np.linspace(0, 1.0, 4)
        # Peak at idx 2 (=100); idx 3 is below threshold (=10)
        stress = np.array([10.0, 50.0, 100.0, 10.0])
        result = CalibrationExperimentLoader.detect_loading_window(
            stress, time, stress_drop_fraction=0.80,
        )
        # Only the peak is at or above 80 → end = 2
        assert result == (0, 2)

    def test_custom_drop_fraction(self):
        """Tighter threshold (95%) → end fires earlier in the decay."""
        time = np.linspace(0, 1.0, 6)
        stress = np.array([10.0, 50.0, 100.0, 90.0, 80.0, 70.0])
        # Drop fraction 0.95 → threshold = 95
        # idx 3 = 90 < 95; the last one over it is the peak → end = 2
        result = CalibrationExperimentLoader.detect_loading_window(
            stress, time, stress_drop_fraction=0.95,
        )
        assert result == (0, 2)

    def test_i_end_capped_when_below_start(self):
        """If detection yields i_end < i_start, fall back to full range."""
        # Start at idx 3 (first time >= 0). Peak at idx 0; drop at idx 1.
        # Naive end would be 0 < 3 → fallback to n-1.
        time = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        # Make first sample the peak; subsequent immediately below threshold
        stress = np.array([100.0, 10.0, 10.0, 10.0, 10.0])
        # But shift start by using all-negative early time? Can't easily.
        # Instead, force start>0 by giving negative early times:
        time = np.array([-0.3, -0.2, -0.1, 0.0, 0.1])
        # Peak at idx 0 (pre-trigger); drop at idx 1.
        # Detected end = 0, start = 3 → 0 < 3 → fallback
        result = CalibrationExperimentLoader.detect_loading_window(
            stress, time, stress_drop_fraction=0.80,
        )
        assert result == (3, 4)  # start = first nonneg, end = n-1 fallback

    def test_default_drop_fraction(self):
        """Default 0.80 is used when not supplied."""
        time = np.linspace(0, 1.0, 6)
        stress = np.array([10.0, 50.0, 100.0, 90.0, 70.0, 50.0])
        # Default 0.80 → threshold = 80
        # idx 3 = 90 is the last one over it (idx 4 = 70) → end = 3
        result = CalibrationExperimentLoader.detect_loading_window(stress, time)
        assert result == (0, 3)


# ============================================================================
# _apply_quality_gate — pure-logic short-circuits + criteria evaluation
# ============================================================================
# DQV query helpers monkeypatched so we test only the gating logic.

class TestLoaderRulesForOtherReaders:
    """The window and T* other readers check a card's ranges in (2026-12-27)."""

    def test_the_mask_is_the_detected_window(self):
        time = np.array([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4])
        stress = np.array([0.0, 50.0, 100.0, 90.0, 40.0, 10.0])
        mask = CalibrationExperimentLoader.loading_window_mask(stress, time)
        i_start, i_end = CalibrationExperimentLoader.detect_loading_window(
            stress, time, CalibrationExperimentLoader.DEFAULT_STRESS_DROP_FRACTION)
        assert mask.tolist() == [i_start <= i <= i_end for i in range(6)]
        # From the first t >= 0 sample to the last at 80 % of the peak or above.
        assert mask.tolist() == [False, True, True, True, False, False]
        assert not CalibrationExperimentLoader.loading_window_mask([], []).size

    def test_tstar_from_the_temperature_rise(self):
        tstar = CalibrationExperimentLoader.homologous_temperature_rise(
            np.array([-5.0, 0.0, 135.5, 5000.0]), 1648.0, 293.0)
        assert tstar.tolist() == pytest.approx([0.0, 0.0, 0.1, 1.0])
        assert CalibrationExperimentLoader.homologous_temperature_rise(
            np.array([10.0]), 293.0, 293.0).tolist() == [0.0]


class TestApplyQualityGateNoCriteria:
    """Empty criteria → short-circuit pass without ever calling the DQV
    query helpers."""

    def test_no_criteria_at_all(self, loader, monkeypatch):
        # Sentinel: spy that fires if helper were called
        called = {"measurements": False, "annotations": False}
        monkeypatch.setattr(loader, "_get_quality_measurements",
                            lambda uri: (called.__setitem__("measurements", True), {})[1])
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: (called.__setitem__("annotations", True), set())[1])
        passed, reason, metrics, annotations = loader._apply_quality_gate(
            "dyn:Test_X", None, None,
        )
        assert passed is True
        assert reason is None
        assert metrics == {}
        assert annotations == set()
        # Both helpers must NOT have been called — the short-circuit fires first
        assert called == {"measurements": False, "annotations": False}

    def test_empty_dicts_treated_as_no_criteria(self, loader, monkeypatch):
        """`bool({})` is False → still short-circuits."""
        monkeypatch.setattr(loader, "_get_quality_measurements", lambda uri: {})
        monkeypatch.setattr(loader, "_get_quality_annotations", lambda uri: set())
        passed, reason, _, _ = loader._apply_quality_gate("dyn:Test_X", {}, {})
        assert passed is True
        assert reason is None


class TestApplyQualityGateMeasurementChecks:

    def test_passing_metric(self, loader, monkeypatch):
        monkeypatch.setattr(loader, "_get_quality_measurements",
                            lambda uri: {"dyn:Metric_FBC_Plateau": 0.95})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: set())
        criteria = {"dyn:Metric_FBC_Plateau": (">=", 0.80)}
        passed, reason, metrics, _ = loader._apply_quality_gate(
            "dyn:Test_X", criteria, None,
        )
        assert passed is True
        assert reason is None
        assert metrics == {"dyn:Metric_FBC_Plateau": 0.95}

    def test_failing_metric_returns_reason(self, loader, monkeypatch):
        monkeypatch.setattr(loader, "_get_quality_measurements",
                            lambda uri: {"dyn:Metric_FBC_Plateau": 0.70})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: set())
        criteria = {"dyn:Metric_FBC_Plateau": (">=", 0.80)}
        passed, reason, _, _ = loader._apply_quality_gate(
            "dyn:Test_X", criteria, None,
        )
        assert passed is False
        assert "Metric_FBC_Plateau" in reason
        assert "0.7" in reason
        assert ">=" in reason and "0.8" in reason

    def test_missing_metric_returns_not_found_reason(self, loader, monkeypatch):
        monkeypatch.setattr(loader, "_get_quality_measurements",
                            lambda uri: {"dyn:Metric_Other": 0.5})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: set())
        criteria = {"dyn:Metric_FBC_Plateau": (">=", 0.80)}
        passed, reason, _, _ = loader._apply_quality_gate(
            "dyn:Test_X", criteria, None,
        )
        assert passed is False
        assert "not found on trust card" in reason

    def test_unsupported_operator_raises(self, loader, monkeypatch):
        monkeypatch.setattr(loader, "_get_quality_measurements",
                            lambda uri: {"dyn:Metric_X": 0.5})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: set())
        criteria = {"dyn:Metric_X": ("!=", 0.0)}  # unsupported op
        with pytest.raises(ValueError, match="Unsupported operator"):
            loader._apply_quality_gate("dyn:Test_X", criteria, None)


class TestApplyQualityGateAnnotationChecks:

    def test_required_annotation_present_passes(self, loader, monkeypatch):
        monkeypatch.setattr(loader, "_get_quality_measurements", lambda uri: {})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: {"dyn:ValidForPlasticFlow"})
        passed, reason, _, anns = loader._apply_quality_gate(
            "dyn:Test_X", None, {"dyn:ValidForPlasticFlow": True},
        )
        assert passed is True
        assert reason is None

    def test_required_annotation_absent_fails(self, loader, monkeypatch):
        monkeypatch.setattr(loader, "_get_quality_measurements", lambda uri: {})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: {"dyn:OtherAnnotation"})
        passed, reason, _, _ = loader._apply_quality_gate(
            "dyn:Test_X", None, {"dyn:ValidForPlasticFlow": True},
        )
        assert passed is False
        assert "ValidForPlasticFlow" in reason
        assert "not present" in reason

    def test_forbidden_annotation_present_fails(self, loader, monkeypatch):
        monkeypatch.setattr(loader, "_get_quality_measurements", lambda uri: {})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: {"dyn:BarrelingDetected"})
        passed, reason, _, _ = loader._apply_quality_gate(
            "dyn:Test_X", None, {"dyn:BarrelingDetected": False},
        )
        assert passed is False
        assert "BarrelingDetected" in reason
        assert "must be absent" in reason

    def test_forbidden_annotation_absent_still_requires_trust_card(
        self, loader, monkeypatch,
    ):
        """Per the 'no trust card → exclude' contract: even a 'must be
        absent' annotation criterion requires the trust card to exist.

        Semantic: absence in a NON-EXISTENT trust card != absence in a
        PRESENT-but-unmarked trust card. The former means "no one
        assessed this test"; the latter means "assessed and not flagged".
        Forbidden-annotation criteria need a present trust card to be
        meaningful — without one, the gate fires the no-trust-card
        branch first, before reaching the annotation check.

        This is a subtle but defensible contract — pinned so a future
        refactor that relaxes the no-trust-card guard surfaces deliberately.
        """
        monkeypatch.setattr(loader, "_get_quality_measurements", lambda uri: {})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: set())
        passed, reason, _, _ = loader._apply_quality_gate(
            "dyn:Test_X", None, {"dyn:BarrelingDetected": False},
        )
        assert passed is False
        assert "no ScienceTrustCard" in reason

    def test_forbidden_annotation_absent_passes_with_trust_card(
        self, loader, monkeypatch,
    ):
        """When the trust card EXISTS (annotations set non-empty) and the
        forbidden annotation is among the present-but-not-listed ones,
        the gate passes. Pins the contrast with the no-trust-card case
        above."""
        monkeypatch.setattr(loader, "_get_quality_measurements", lambda uri: {})
        # Some other annotation is present → trust card exists, but our
        # forbidden one is absent
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: {"dyn:SomeOtherAnnotation"})
        passed, reason, _, _ = loader._apply_quality_gate(
            "dyn:Test_X", None, {"dyn:BarrelingDetected": False},
        )
        assert passed is True
        assert reason is None


class TestApplyQualityGateNoTrustCard:

    def test_criteria_present_but_no_dqv_excludes(self, loader, monkeypatch):
        """If criteria are supplied but the test has no DQV (empty metrics
        AND empty annotations), exclude with a specific reason."""
        monkeypatch.setattr(loader, "_get_quality_measurements", lambda uri: {})
        monkeypatch.setattr(loader, "_get_quality_annotations", lambda uri: set())
        criteria = {"dyn:Metric_FBC_Plateau": (">=", 0.80)}
        passed, reason, _, _ = loader._apply_quality_gate(
            "dyn:Test_X", criteria, None,
        )
        assert passed is False
        assert "no ScienceTrustCard" in reason


class TestApplyQualityGateUriNormalization:
    """The gate accepts criteria with full URIs OR prefixed-short-form keys.
    Full URIs get normalized to ``dyn:`` form (matching the format DQV query
    helpers return)."""

    def test_full_uri_criteria_match_prefixed_metrics(self, loader, monkeypatch):
        """Caller passes a full URI key; metrics come back prefixed —
        normalization makes them match."""
        full_uri = "https://dynamat.utep.edu/ontology#Metric_FBC_Plateau"
        monkeypatch.setattr(loader, "_get_quality_measurements",
                            lambda uri: {"dyn:Metric_FBC_Plateau": 0.95})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: set())
        passed, reason, _, _ = loader._apply_quality_gate(
            "dyn:Test_X", {full_uri: (">=", 0.80)}, None,
        )
        assert passed is True

    def test_full_uri_annotation_normalization(self, loader, monkeypatch):
        full_uri = "https://dynamat.utep.edu/ontology#ValidForPlasticFlow"
        monkeypatch.setattr(loader, "_get_quality_measurements", lambda uri: {})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: {"dyn:ValidForPlasticFlow"})
        passed, _, _, _ = loader._apply_quality_gate(
            "dyn:Test_X", None, {full_uri: True},
        )
        assert passed is True


class TestExtractReferenceStrainRate:
    """Bounds-card ``dyn:hasReferenceStrainRate`` extraction against the
    real ontology graph (session fixture — no specimen files needed).

    SS316's card was re-authored 2026-06-09 and A356's 2026-06-11, both in
    the dynamic convention (2000 /s and 3000 /s respectively); Al6061-T6's
    card carries no annotation and must return ``None`` so the loader keeps
    its 1.0 /s fallback (back-compat for quasi-static-convention cards).

    The bounds cards are user-contributed individuals in the user-data tree,
    not shipped ontology, so the class skips through
    ``require_user_materials`` where that tree is absent (CI, a fresh
    clone). Without the guard the first two tests fail there and the third
    passes vacuously, because an absent card also yields ``None``."""

    @pytest.fixture
    def real_loader(
        self, ontology_manager, require_user_materials,
    ) -> CalibrationExperimentLoader:
        return CalibrationExperimentLoader(ontology_manager)

    def test_ss316_card_declares_2000(self, real_loader):
        value = real_loader._extract_reference_strain_rate(
            "https://dynamat.utep.edu/ontology#SS316_JCBounds"
        )
        assert value == pytest.approx(2000.0)

    def test_a356_card_declares_3000(self, real_loader):
        value = real_loader._extract_reference_strain_rate(
            "https://dynamat.utep.edu/ontology#A356_JCBounds"
        )
        assert value == pytest.approx(3000.0)

    def test_al6061_card_without_annotation_returns_none(self, real_loader):
        value = real_loader._extract_reference_strain_rate(
            "https://dynamat.utep.edu/ontology#Al6061_T6_JCBounds"
        )
        assert value is None

    def test_empty_uri_returns_none(self, loader):
        # Guard path — no SPARQL call, works on the stub loader.
        assert loader._extract_reference_strain_rate("") is None


_TS_DYN = "https://dynamat.utep.edu/ontology#"
_TSTAR_KEY = _TS_DYN + "hasSurfaceTstarRef"


class TestResolveSurfaceTstarRef:
    """The one precedence rule for a run's OOD surface slice: run pin,
    bounds card, dataset mid-envelope, generator 0.15.

    Every wizard consumer (training-time CSVs, OOD page spinner, Export
    and Residual Overlay rebuilds, ensemble merge, EnsembleRunner) calls
    it, so the ``dyn:hasSurfaceTstarRef`` a run records and the slice its
    CSVs describe cannot diverge -- the re-merged SS316 Ensemble_001
    once said 0.04 on the TTL beside CSVs sliced at the member's 0.08.
    Before 2026-11-03 the card tier did not exist anywhere.
    """

    @staticmethod
    def _dataset(ts_hi=0.08, card=None):
        from types import SimpleNamespace
        return SimpleNamespace(T_star_range=(0.0, ts_hi), surface_tstar_ref=card)

    def test_pin_wins_over_card(self):
        got = resolve_surface_tstar_ref(
            {_TSTAR_KEY: 0.08}, self._dataset(card=0.05))
        assert got == pytest.approx(0.08)

    def test_card_wins_over_mid_envelope(self):
        got = resolve_surface_tstar_ref({}, self._dataset(ts_hi=0.08, card=0.05))
        assert got == pytest.approx(0.05)

    def test_no_config_reads_the_card(self):
        # Training time: no CalibrationConfig payload exists yet.
        got = resolve_surface_tstar_ref(None, self._dataset(card=0.05))
        assert got == pytest.approx(0.05)

    def test_unparseable_pin_falls_to_card(self):
        got = resolve_surface_tstar_ref(
            {_TSTAR_KEY: "not-a-number"}, self._dataset(card=0.05))
        assert got == pytest.approx(0.05)

    def test_no_card_falls_back_to_mid_envelope(self):
        got = resolve_surface_tstar_ref({}, self._dataset(ts_hi=0.08))
        assert got == pytest.approx(0.04)

    def test_no_dataset_falls_back_to_generator_default(self):
        assert resolve_surface_tstar_ref(None, None) == pytest.approx(0.15)
        assert resolve_surface_tstar_ref({}, object()) == pytest.approx(0.15)


class TestExtractSurfaceTstarRef:
    """Card ``dyn:hasSurfaceTstarRef`` reaches the dataset the way
    ``edot_ref`` does: folder cards from the discovery cache, graph cards
    by SPARQL, refreshed on a family rebind."""

    _CARD = _TS_DYN + "_TestBoundsCard"

    @pytest.fixture
    def graph_loader(self):
        from rdflib import Literal
        from rdflib.namespace import XSD
        from dynamat.ontology.query.sparql_executor import SPARQLExecutor

        om = StubOM()
        om.graph.add((URIRef(self._CARD), URIRef(_TSTAR_KEY),
                      Literal(0.07, datatype=XSD.double)))
        om.sparql_executor = SPARQLExecutor(om.graph, om.namespace_manager)
        return CalibrationExperimentLoader(om)

    def test_empty_uri_returns_none(self, loader):
        assert loader._extract_surface_tstar_ref("") is None

    def test_folder_card_served_from_cache(self, loader):
        from types import SimpleNamespace
        loader._folder_cards[self._CARD] = SimpleNamespace(surface_tstar_ref=0.06)
        assert loader._extract_surface_tstar_ref(self._CARD) == pytest.approx(0.06)

    def test_graph_card_read_by_sparql(self, graph_loader):
        assert graph_loader._extract_surface_tstar_ref(
            self._CARD) == pytest.approx(0.07)

    def test_graph_card_without_value_returns_none(self, graph_loader):
        assert graph_loader._extract_surface_tstar_ref(
            _TS_DYN + "_OtherCard") is None

    def test_rebind_refreshes_the_card_value(self, loader, monkeypatch):
        """A family switch resolves another card; its T* ref must follow,
        or the run would slice at the previous family's recommendation."""
        from types import SimpleNamespace
        new_card = _TS_DYN + "_NewFamilyCard"
        loader._folder_cards[new_card] = SimpleNamespace(
            surface_tstar_ref=0.06, edot_ref=None)
        monkeypatch.setattr(
            loader, "_resolve_model",
            lambda family, uri: SimpleNamespace(key="zerilli_armstrong_fcc"),
        )
        monkeypatch.setattr(
            loader, "_resolve_bounds",
            lambda *a, **k: ParameterBounds(bounds={}, source_uri=new_card),
        )
        ds = SimpleNamespace(material_uri=_TS_DYN + "SS316", material_name="SS316",
                             surface_tstar_ref=0.10)
        ds.as_loaded = ds
        loader.rebind_model(ds, "zerilli_armstrong")
        assert ds.surface_tstar_ref == pytest.approx(0.06)


class TestApplyQualityGateReturnShape:

    def test_returns_four_tuple(self, loader, monkeypatch):
        """All four return slots are always populated, even on early exits."""
        result = loader._apply_quality_gate("dyn:Test_X", None, None)
        assert len(result) == 4
        passed, reason, metrics, annotations = result
        assert isinstance(passed, bool)
        assert isinstance(metrics, dict)
        assert isinstance(annotations, set)

    def test_metrics_and_annotations_propagated_on_failure(
        self, loader, monkeypatch,
    ):
        """When a check fails, the metrics + annotations dicts still come
        back so callers can record them in the audit manifest."""
        monkeypatch.setattr(loader, "_get_quality_measurements",
                            lambda uri: {"dyn:Metric_X": 0.5})
        monkeypatch.setattr(loader, "_get_quality_annotations",
                            lambda uri: {"dyn:SomeAnnotation"})
        criteria = {"dyn:Metric_X": (">=", 1.0)}  # fails
        passed, reason, metrics, anns = loader._apply_quality_gate(
            "dyn:Test_X", criteria, None,
        )
        assert passed is False
        assert metrics == {"dyn:Metric_X": 0.5}
        assert anns == {"dyn:SomeAnnotation"}


class TestInputFiles:
    """The processed CSVs a dataset was read from, and their checksums (2026-12-15)."""

    NAME = "DYNML_A356_0001_SHPBTest_processed"

    @staticmethod
    def _dataset():
        arr = np.array([0.0, 1.0])
        tests, manifest = [], []
        for i in (1, 2):
            ids = dict(test_uri=f"http://x/T{i}", specimen_uri=f"http://x/S{i}",
                       test_id=f"T{i}", specimen_id=f"S{i}")
            file = dict(file_uri=f"http://x/F{i}", file_checksum=str(i) * 64,
                        analysis_uri=f"http://x/A{i}" if i == 1 else "")
            tests.append(SHPBTestData(**ids, **file, time=arr, stress=arr, strain=arr,
                                      strain_rate=arr, T_star=arr, w_point=arr))
            manifest.append(SHPBTestManifestEntry(**ids, **file, included=True))
        return CalibrationDataset(
            material_uri="http://x/M", material_name="M", tests=tests, manifest=manifest,
            density=1.0, specific_heat=1.0, melting_point=1.0, T_room=1.0,
            jc_bounds=ParameterBounds(bounds={}))

    def test_used_tests_only(self):
        dataset = self._dataset()
        assert dataset.used_files() == {"http://x/F1": "1" * 64, "http://x/F2": "2" * 64}
        assert dataset.used_analyses() == {"http://x/T1": "http://x/A1"}  # T2's is not recorded
        kept = dataset.with_exclusions(["http://x/T1"])
        assert kept.used_files() == {"http://x/F2": "2" * 64}
        assert kept.used_analyses() == {}
        assert [row["file_checksum"] for row in kept.manifest_records()] == ["", "2" * 64]
        assert [row["analysis_uri"] for row in kept.manifest_records()] == ["", ""]

    def test_parse_csv_takes_the_bytes(self):
        parsed = CalibrationExperimentLoader._parse_csv(b"a, b\r\n1.5,2\r\n3,nan\r\n")
        assert list(parsed) == ["a", "b"]
        assert parsed["a"].tolist() == [1.5, 3.0] and np.isnan(parsed["b"][1])

    def test_status_is_confirmed_on_the_record_on_disk(self, loader, tmp_path):
        """The shared graph keeps the record parsed first in a session; a
        test analysed again since then must not be reported as changed."""
        csv = tmp_path / "processed" / f"{self.NAME}.csv"
        csv.parent.mkdir()
        csv.write_bytes(b"new")
        test = PC.DYN[self.NAME.removesuffix("_processed")]

        def source(content):
            digest = PC.digest_bytes(content)
            uri = str(PC.DYN[PC.processed_file_name(record_path.stem, "csv", digest)])
            return loader._file_source(str(test), csv, uri, digest)

        def describe(graph, content, node, analysis=None):
            graph.add((test, PC.DYN.hasAnalysisFile, node))
            graph.add((node, PC.DYN.hasFileName, Literal(csv.name)))
            PC.write_checksum(graph, node, PC.digest_bytes(content))
            if analysis is not None:
                graph.add((node, PROV.wasGeneratedBy, analysis))

        record_path = tmp_path / "DYNML_A356_0001_SHPBTest.ttl"
        assert source(b"new") == (PC.NOT_RECORDED, "")

        # A record written before 2026-12-19: one node name for every version, no analysis.
        describe(loader.om.loader.graph, b"old", PC.DYN[f"{self.NAME}_csv"])
        record, analysis = Graph(), PC.DYN[f"{record_path.stem}_Analysis_20261219T101500"]
        name = PC.processed_file_name(record_path.stem, "csv", PC.digest_bytes(b"new"))
        describe(record, b"new", PC.DYN[name], analysis)
        record.serialize(record_path, format="turtle")
        assert source(b"new") == (PC.SAME, str(analysis))
        assert source(b"old") == (PC.SAME, "")

        csv.write_bytes(b"edited since")
        assert source(b"edited since") == (PC.DIFFERS, "")


class TestResolveCsvPathMultiRoot:
    """Pin the multi-root CSV resolution + the ``None``-default fix.

    Regression: ``_resolve_csv_path`` previously took a single
    ``specimens_dir`` that defaulted to ``None`` in :meth:`load`, crashing
    on ``None / folder_name`` (and could not see the restricted root after
    the export-control union-reads refactor).  It now takes the
    ``specimen_scan_dirs`` tuple and searches every root in order.  Both
    tests force the glob-fallback branch by stubbing the SPARQL executor to
    return no AnalysisFile rows.
    """

    class _NoHitSparql:
        def execute_query(self, *args, **kwargs):
            return []

    def test_globs_processed_csv_under_second_root(self, loader, tmp_path):
        """A CSV present only under the restricted (second) root resolves."""
        loader.sparql = self._NoHitSparql()
        open_root = tmp_path / "specimens"
        restricted_root = tmp_path / "restricted" / "specimens"
        sid = "DYNML-A356-0001"
        proc = restricted_root / sid / "processed"
        proc.mkdir(parents=True)
        csv = proc / f"{sid}_SHPBTest_processed.csv"
        csv.write_text("time_windowed,true_stress_1w\n0,0\n")

        found = loader._resolve_csv_path(
            "https://dynamat.utep.edu/ontology#DYNML_A356_0001_SHPBTest",
            sid,
            (open_root, restricted_root),
        )
        assert found == csv

    def test_returns_none_when_absent_under_all_roots(self, loader, tmp_path):
        """No crash + ``None`` when the specimen folder is under no root."""
        loader.sparql = self._NoHitSparql()
        found = loader._resolve_csv_path(
            "https://dynamat.utep.edu/ontology#DYNML_A356_0001_SHPBTest",
            "DYNML-A356-0001",
            (tmp_path / "a", tmp_path / "b"),
        )
        assert found is None


# ============================================================================
# P3b gate — crystal-aware Zerilli-Armstrong bounds resolution
# ============================================================================

_DYN = "https://dynamat.utep.edu/ontology#"


class TestResolveModel:
    """``_resolve_model`` maps a model *family* to its concrete descriptor,
    reading ``dyn:hasCrystalStructure`` only for selector-driven families."""

    @pytest.fixture
    def real_loader(self, ontology_manager) -> CalibrationExperimentLoader:
        return CalibrationExperimentLoader(ontology_manager)

    def test_johnson_cook_needs_no_descriptor(self, real_loader):
        # Single-variant family resolves without touching the material.
        model = real_loader._resolve_model("johnson_cook", _DYN + "Specimen")
        assert model.key == "johnson_cook"

    def test_unknown_family_raises(self, real_loader):
        with pytest.raises(ValueError, match="Unknown constitutive model family"):
            real_loader._resolve_model("no_such_family", _DYN + "Specimen")

    def test_za_without_crystal_structure_raises(self, real_loader):
        # dyn:Specimen carries no hasCrystalStructure → cannot pick FCC/BCC.
        with pytest.raises(ValueError, match="hasCrystalStructure"):
            real_loader._resolve_model("zerilli_armstrong", _DYN + "Specimen")

    def test_za_on_hcp_material_raises(self, real_loader, monkeypatch):
        # MAT_065 has FCC and BCC branches only: an HCP material (Ti alloys)
        # gets the documented ValueError, not the registry's KeyError.
        monkeypatch.setattr(real_loader, "_query_crystal_structure", lambda uri: "HCP")
        with pytest.raises(ValueError, match="no HCP variant.*zerilli_armstrong_fcc"):
            real_loader._resolve_model("zerilli_armstrong", _DYN + "TestTi")
        assert real_loader._resolve_model("johnson_cook", _DYN + "TestTi").key == "johnson_cook"


class TestExtractZABoundsFromFCCCard:
    """``_extract_bounds`` reads the shipped FCC fallback card with the ZA-FCC
    model's predicate map — runs against the real session graph (no mutation)."""

    @pytest.fixture
    def real_loader(self, ontology_manager) -> CalibrationExperimentLoader:
        return CalibrationExperimentLoader(ontology_manager)

    def test_extract_six_fcc_params(self, real_loader):
        from dynamat.models.constitutive import get_model

        za = get_model("zerilli_armstrong_fcc")
        bounds = real_loader._extract_bounds(_DYN + "FCCMetalZABounds", za)
        assert bounds is not None
        assert bounds.names() == ("C1", "C2", "C3", "C4", "C5", "m")
        assert bounds.source_uri == _DYN + "FCCMetalZABounds"
        # The checksum of the card's values in the graph they were read from.
        from dynamat.ontology.card_digest import card_value_digest

        assert bounds.value_digest == card_value_digest(
            real_loader.sparql.graph, _DYN + "FCCMetalZABounds")
        assert len(bounds.value_digest) == 64
        # Spot-check corridors from za_calibration_individuals.ttl.
        assert bounds["C1"] == (1.0, 1500.0)
        assert bounds["C3"] == (0.0001, 0.02)
        assert bounds["m"] == (0.05, 1.5)


class TestResolveZABoundsGate:
    """P3b gate: an FCC material resolves ``dyn:FCCMetalZABounds`` into a
    :class:`ParameterBounds` carrying the six FCC params.

    The real ``dyn:A356`` / ``dyn:SS316`` material individuals live in the
    external data dir and do not yet carry ``dyn:hasCrystalStructure`` (a
    data-dir task), so the gate mints a synthetic FCC material into an
    isolated copy of the real ontology graph (which already ships
    ``dyn:FCCMetalZABounds`` + ``dyn:FCC`` + ``dyn:Metal``)."""

    @pytest.fixture
    def fcc_loader(self, ontology_manager):
        from rdflib import Graph, Namespace, URIRef
        from dynamat.ontology.query.sparql_executor import SPARQLExecutor

        DYN = Namespace(_DYN)
        RDF_TYPE = URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")

        graph = Graph()
        for triple in ontology_manager.loader.graph:
            graph.add(triple)
        mat = URIRef(_DYN + "_TestFCCMaterial")
        graph.add((mat, RDF_TYPE, DYN.Metal))
        graph.add((mat, DYN.hasCrystalStructure, DYN.FCC))

        ns = ontology_manager.namespace_manager

        class _StubLoader:
            pass

        class _StubOM:
            pass

        om = _StubOM()
        om.namespace_manager = ns
        om.sparql_executor = SPARQLExecutor(graph, ns)
        om.loader = _StubLoader()
        om.loader.graph = graph
        return CalibrationExperimentLoader(om), str(mat)

    def test_query_crystal_structure(self, fcc_loader):
        loader, mat_uri = fcc_loader
        assert loader._query_crystal_structure(mat_uri) == "FCC"

    def test_resolve_model_picks_fcc_variant(self, fcc_loader):
        loader, mat_uri = fcc_loader
        model = loader._resolve_model("zerilli_armstrong", mat_uri)
        assert model.key == "zerilli_armstrong_fcc"

    def test_resolves_fcc_fallback_into_parameter_bounds(self, fcc_loader):
        loader, mat_uri = fcc_loader
        model = loader._resolve_model("zerilli_armstrong", mat_uri)
        bounds = loader._resolve_za_bounds(mat_uri, model)
        assert isinstance(bounds, ParameterBounds)
        assert bounds.names() == ("C1", "C2", "C3", "C4", "C5", "m")
        assert bounds.source_uri == _DYN + "FCCMetalZABounds"
        assert bounds.level == 1
        assert bounds["C1"] == (1.0, 1500.0)
        assert bounds["m"] == (0.05, 1.5)


class TestSuggestedInputDomain:
    """``CalibrationDataset.suggested_input_domain`` — the wizard's defaults.

    The Input Domain form group carries no ``gui:hasDefaultValue``: a static
    default would freeze one campaign's numbers into the T-Box.  The values
    come from here instead, so they track whichever tests are currently
    included and the operator edits a real number rather than guessing.
    """

    def _test(
        self, uri: str, rate: float, ramp: int = 0,
        strain_hi: float = 0.3, tstar_hi: float = 0.08,
    ) -> SHPBTestData:
        """Synthetic test holding ``rate``, optionally with a masked ramp."""
        n = 20
        rates = np.full(n, rate)
        w = np.ones(n)
        if ramp:
            rates[:ramp] = np.linspace(0.0, rate, ramp)
            w[:ramp] = 0.0
        return SHPBTestData(
            test_uri=uri, specimen_uri=uri + "/spec",
            test_id=uri.rsplit("/", 1)[-1], specimen_id="S",
            time=np.linspace(0.0, 1.0, n),
            stress=np.full(n, 100.0),
            strain=np.linspace(0.0, strain_hi, n),
            strain_rate=rates,
            T_star=np.linspace(0.0, tstar_hi, n),
            w_point=w,
        )

    def _dataset(self, *tests: SHPBTestData) -> CalibrationDataset:
        return CalibrationDataset(
            material_uri="dyn:A356", material_name="A356",
            tests=list(tests), manifest=[],
            density=2700.0, specific_heat=896.0,
            melting_point=933.0, T_room=293.0,
            jc_bounds=_jc_bounds(), edot_ref=2000.0,
        )

    def test_reports_all_three_axes(self):
        ds = self._dataset(self._test("http://x/T1", 1000.0),
                           self._test("http://x/T2", 4000.0))
        box = ds.suggested_input_domain()
        assert set(box) == {"eps", "rate", "tstar"}

    def test_rate_edges_are_the_sustained_envelope(self):
        ds = self._dataset(self._test("http://x/T1", 1000.0),
                           self._test("http://x/T2", 4000.0))
        lo, hi = ds.suggested_input_domain()["rate"]
        assert lo == pytest.approx(1000.0)
        assert hi == pytest.approx(4000.0)

    def test_strain_and_tstar_edges_are_pooled_min_max(self):
        ds = self._dataset(
            self._test("http://x/T1", 1000.0, strain_hi=0.2, tstar_hi=0.05),
            self._test("http://x/T2", 4000.0, strain_hi=0.5, tstar_hi=0.09),
        )
        box = ds.suggested_input_domain()
        assert box["eps"] == (pytest.approx(0.0), pytest.approx(0.5))
        assert box["tstar"] == (pytest.approx(0.0), pytest.approx(0.09))

    def test_masked_ramp_does_not_reach_any_edge(self):
        # Same reason the trainer masks: the ramp-through-zero is not a
        # condition any test held.
        ds = self._dataset(self._test("http://x/T1", 1000.0, ramp=8),
                           self._test("http://x/T2", 4000.0, ramp=8))
        box = ds.suggested_input_domain()
        assert box["rate"][0] == pytest.approx(1000.0)
        assert box["eps"][0] > 0.0
        assert box["tstar"][0] > 0.0

    def test_suggestion_follows_exclusions(self):
        ds = self._dataset(self._test("http://x/T1", 500.0),
                           self._test("http://x/T2", 1000.0),
                           self._test("http://x/T3", 4000.0))
        assert ds.suggested_input_domain()["rate"][0] == pytest.approx(500.0)
        thinned = ds.with_exclusions(["http://x/T1"])
        assert thinned.suggested_input_domain()["rate"][0] == pytest.approx(1000.0)

    def test_empty_campaign_returns_renderable_edges(self):
        # A caller must be able to render the fields without special-casing.
        box = self._dataset().suggested_input_domain()
        assert box == {"eps": (0.0, 1.0), "rate": (1.0, 1.0),
                       "tstar": (0.0, 1.0)}

    # -- data_support: the sibling span, differing only on rate hi ----

    def test_data_support_ceiling_is_the_largest_sustained_rate(self):
        """Not the pooled instantaneous maximum.

        Two tests sustaining 1000 and 3000 /s, each ramping through a
        transient 4700 /s spike inside the window.  The training box
        takes the spike as its ceiling — the branch is scaled to cover
        it — but no specimen *held* it, so a tabulated load curve at
        4000 /s has no data behind it.  ``data_support`` reports the
        sustained ceiling so a consumer can say so.
        """
        a, b = self._test("u/a", 1000.0), self._test("u/b", 3000.0)
        a.strain_rate[5] = 4700.0
        b.strain_rate[5] = 4700.0
        ds = self._dataset(a, b)
        assert ds.suggested_input_domain()["rate"][1] == pytest.approx(4700.0)
        assert ds.data_support()["rate"][1] == pytest.approx(3000.0)

    def test_data_support_floor_matches_the_input_domain(self):
        """Both floors are the smallest per-test sustained rate."""
        ds = self._dataset(self._test("u/a", 1000.0), self._test("u/b", 3000.0))
        assert (
            ds.data_support()["rate"][0]
            == pytest.approx(ds.suggested_input_domain()["rate"][0])
        )

    def test_data_support_agrees_on_the_other_two_axes(self):
        ds = self._dataset(self._test("u/a", 1000.0), self._test("u/b", 3000.0))
        support, box = ds.data_support(), ds.suggested_input_domain()
        assert support["eps"] == box["eps"]
        assert support["tstar"] == box["tstar"]

    def test_data_support_ignores_the_masked_ramp(self):
        ds = self._dataset(self._test("u/a", 2000.0, ramp=8))
        lo, hi = ds.data_support()["rate"]
        assert lo == pytest.approx(2000.0)
        assert hi == pytest.approx(2000.0)

    def test_data_support_follows_exclusions(self):
        ds = self._dataset(self._test("u/a", 1000.0), self._test("u/b", 3000.0))
        assert ds.data_support()["rate"][1] == pytest.approx(3000.0)
        assert (
            ds.with_exclusions({"u/b"}).data_support()["rate"][1]
            == pytest.approx(1000.0)
        )

    def test_data_support_empty_campaign_returns_renderable_edges(self):
        assert self._dataset().data_support() == {
            "eps": (0.0, 1.0), "rate": (1.0, 1.0), "tstar": (0.0, 1.0),
        }


# ============================================================================
# The response end (dyn:hasResponseEndIndex, 2026-12-10)
# ============================================================================

class TestResponseEnd:
    """The loading and assessment windows end at the operator's response end at the latest."""

    DYN = "https://dynamat.utep.edu/ontology#"

    def _loader(self, end):
        from rdflib import BNode, Literal
        from rdflib.namespace import XSD

        from dynamat.ontology.query.sparql_executor import SPARQLExecutor

        om = StubOM()
        test, align = URIRef(self.DYN + "T1"), BNode()
        om.graph.add((test, URIRef(self.DYN + "hasAlignmentParams"), align))
        if end is not None:
            om.graph.add((align, URIRef(self.DYN + "hasResponseEndIndex"), Literal(end, datatype=XSD.integer)))
        om.sparql_executor = SPARQLExecutor(om.graph, om.namespace_manager)
        return CalibrationExperimentLoader(om)

    def test_read_from_the_alignment_params(self):
        assert self._loader(1500)._get_response_end(self.DYN + "T1") == 1500
        assert self._loader(None)._get_response_end(self.DYN + "T1") is None
        assert self._loader(0)._get_response_end(self.DYN + "T1") is None

    def test_the_window_is_found_in_the_response(self):
        # loading to a peak at 1500, unloading; past the cut a larger second peak
        time = np.linspace(-1e-5, 1e-4, 3000)
        stress = np.concatenate([np.linspace(0, 1000, 1500), np.linspace(1000, 900, 500),
                                 np.linspace(900, 3000, 1000)])
        full = CalibrationExperimentLoader._loading_window_in_response(stress, time, 0.8, None)
        cut = CalibrationExperimentLoader._loading_window_in_response(stress, time, 0.8, 2000)
        assert full[2] == 3000 and cut[2] == 2000
        assert full[1] == 2999                      # no drop after the larger peak: the trace's end
        assert cut[1] == 1999                       # the response's end (900 > 0.8 * 1000)
        assert cut[0] == full[0]

    def test_a_reload_past_the_response_end_is_left_out(self):
        # peak 1000, full unloading, then a reload to 950: only the cut keeps it out
        stress = np.concatenate([np.linspace(0, 1000, 1000), np.linspace(1000, 100, 1000),
                                 np.linspace(100, 950, 1000)])
        time = np.linspace(0, 1e-4, 3000)
        full = CalibrationExperimentLoader._loading_window_in_response(stress, time, 0.9, None)
        cut = CalibrationExperimentLoader._loading_window_in_response(stress, time, 0.9, 2000)
        assert full[1] == 2999
        assert 1000 <= cut[1] < 1200 and stress[cut[1]] >= 900 > stress[cut[1] + 1]

    def test_a_loaded_test_ends_at_the_response_end(self, tmp_path, monkeypatch):
        """Every array a consumer gets stops at the end; the file keeps the rest."""
        import dynamat.ontology.query.calibration_experiment_loader as CEL
        from dynamat.models.constitutive import JOHNSON_COOK

        n, end = 1000, 600
        t_ms = np.linspace(-0.01, 0.2, n)
        stress = np.concatenate([np.linspace(0, 1000, 400), np.full(200, 950.0),
                                 np.linspace(950, 1200, 400)])   # a reload past the end
        cols = {"time_windowed": t_ms, "true_stress_1w": stress,
                "true_strain_3w": np.linspace(0, 0.2, n),
                "true_strain_rate_3w": np.full(n, 1000.0),
                "adiabatic_temp_rise_1w": np.linspace(0, 50, n)}
        csv_path = tmp_path / "T1_processed.csv"
        csv_path.write_text(",".join(cols) + "\n" + "\n".join(
            ",".join(repr(float(c[i])) for c in cols.values()) for i in range(n)))

        class _Converter:
            def __init__(self, _qudt): pass
            def to_si(self, value, unit): return value + 273.15 if unit == "unit:DEG_C" else value
            def array_to_si(self, values, unit): return np.asarray(values) * 1e-3

        loader = self._loader(end)
        loader.om.qudt_manager = None
        monkeypatch.setattr(CEL, "QUDTConverter", _Converter)
        stubs = {
            "_query_material_code": lambda uri: "M",
            "_load_specimen_files": lambda *a, **k: None,
            "_discover_tests": lambda *a: [{"specimen_uri": self.DYN + "S1", "specimen_id": "S-1",
                                            "test_uri": self.DYN + "T1", "test_id": "T1"}],
            "_get_material_properties": lambda uri: {"density": 8.0, "specific_heat": 500.0,
                                                     "melting_point": 1400.0, "name": "M"},
            "_resolve_model": lambda family, uri: JOHNSON_COOK,
            "_resolve_bounds": lambda *a, **k: ParameterBounds(bounds={}, source_uri=""),
            "_extract_reference_strain_rate": lambda uri: None,
            "_extract_surface_tstar_ref": lambda uri: None,
            "_apply_quality_gate": lambda *a: (True, None, {}, None),
            "_resolve_csv_path": lambda *a: csv_path,
            "_get_science_window": lambda uri: None,
            "_file_source": lambda *a: (PC.NOT_RECORDED, ""),
        }
        for name, fn in stubs.items():
            monkeypatch.setattr(loader, name, fn)

        test = loader.load(self.DYN + "M", specimens_dir=tmp_path,
                           stress_drop_fraction=0.9).tests[0]
        for name in ("time", "stress", "strain", "strain_rate", "T_star", "w_point"):
            assert len(getattr(test, name)) == end, name
        assert test.stress.max() == pytest.approx(1000.0)        # the reload is gone
        assert test.loading_end <= test.assessment_end == end - 1
        assert len(cols["true_stress_1w"]) == n                  # the file is whole

    def test_an_end_past_the_series_is_the_series(self):
        stress, time = np.linspace(0, 1, 100), np.linspace(0, 1, 100)
        assert CalibrationExperimentLoader._loading_window_in_response(stress, time, 0.8, 500)[2] == 100
