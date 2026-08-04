"""Unit tests for dynamat.mechanical.shpb.regenerate.

The regenerator rebuilds a test's ``processed/`` signal files from ``raw/``
plus the parameters stored on its TTL.  These tests cover the deterministic
parts — parameter coercion off the TTL, the reproducibility gate, and the
guarantees that make regeneration reproducible at all.

Validates that:
- Stored-shift alignment is used and the stochastic search is never
  reachable: ``_align`` calls :meth:`PulseAligner.apply_shifts`, and a test
  TTL with no stored transmitted shift is refused rather than re-searched.
- Parameter coercion handles the shapes the TTL actually stores: polarity
  and metric as URIs, k-trials as a delimited string, numerics wrapped in
  QuantityValue dicts.
- The gate compares every shared column — not just the headline
  ``stress_1w`` — reports per-column error, and stays *undecided* rather
  than passing when the reference is unreadable, shares no columns, or
  has a different row count.
- Error is normalised per column by the reference's peak, so a signal
  crossing zero does not report spurious 1.0 / 1e308 disagreements.
- NaN is compared as data: matching positions agree, a one-sided NaN is
  an infinite error rather than being silently dropped.
- The time base comes from the raw time column, not the TTL's
  ``hasSamplingInterval``, which has been observed to disagree with its
  own raw data by ~1000x.
- ``discover_specimens`` backs ``--regenerate all``, listing only folders
  that actually hold an SHPB test TTL.
- A specimen with no test TTL, no raw CSV, or unresolvable equipment is
  skipped with a reason rather than raising.

NOT covered here: numerical fidelity of the regenerated arrays.  That needs
a trustworthy reference — see the module docstring's reproducibility-gate
caveat and `docs`/the branch notes on the pending golden-set re-export.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dynamat.mechanical.shpb import regenerate as R


DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Parameter coercion
# ============================================================================

class TestParameterCoercion:
    """The TTL stores URIs and QuantityValue dicts, not bare scalars."""

    @pytest.mark.parametrize("value,expected", [
        (f"{DYN}TensilePolarity", "tensile"),
        (f"{DYN}CompressivePolarity", "compressive"),
        ("tensile", "tensile"),
        ("compressive", "compressive"),
        (None, "compressive"),
    ])
    def test_polarity(self, value, expected):
        assert R._polarity(value) == expected

    @pytest.mark.parametrize("value,expected", [
        (f"{DYN}PeakMetric", "peak"),
        (f"{DYN}MedianMetric", "median"),
        ("peak", "peak"),
        (None, "median"),
    ])
    def test_metric(self, value, expected):
        assert R._metric(value) == expected

    def test_k_trials_from_delimited_string(self):
        assert R._k_trials("6000,4000,2000") == (6000.0, 4000.0, 2000.0)

    def test_k_trials_from_sequence(self):
        assert R._k_trials([6.0, 4.0]) == (6.0, 4.0)

    def test_k_trials_falls_back_when_empty(self):
        assert R._k_trials(None) == (6000.0, 4000.0, 2000.0)

    def test_k_trials_ignores_unparseable_entries(self):
        assert R._k_trials("6000,,junk,2000") == (6000.0, 2000.0)

    def test_num_unwraps_quantity_value_dict(self):
        props = {f"{DYN}hasPulsePoints": {"value": 15000.0, "unit": "unit:UNITLESS"}}
        assert R._num(props, "hasPulsePoints") == 15000.0

    def test_num_reads_plain_scalar(self):
        assert R._num({f"{DYN}hasPulsePoints": 900}, "hasPulsePoints") == 900

    def test_num_returns_default_when_absent(self):
        assert R._num({}, "hasPulsePoints", 15000) == 15000


# ============================================================================
# Alignment — the reproducibility guarantee
# ============================================================================

class TestAlignmentUsesStoredShifts:
    """Re-running the unseeded search would drift every derived metric."""

    def _state(self, **align):
        state = R.RegenState()
        state.segmented_pulses = {
            'incident': np.ones(64),
            'transmitted': np.ones(64) * 2,
            'reflected': np.ones(64) * 3,
        }
        state.sampling_interval = 13.0
        state.alignment_form_data = {f"{DYN}{k}": v for k, v in align.items()}
        return state

    def test_applies_stored_shifts(self, monkeypatch):
        seen = {}

        def _spy(incident, transmitted, reflected, shift_t, shift_r=0):
            seen['shift_t'], seen['shift_r'] = shift_t, shift_r
            return incident, transmitted, reflected

        monkeypatch.setattr(R.PulseAligner, "apply_shifts", staticmethod(_spy))
        state = self._state(
            hasTransmittedShiftValue=2400, hasReflectedShiftValue=-1250,
        )
        R._align(state)
        assert seen == {'shift_t': 2400, 'shift_r': -1250}

    def test_never_calls_the_stochastic_search(self, monkeypatch):
        def _boom(*a, **k):
            raise AssertionError(
                "PulseAligner.align must never run during regeneration"
            )

        monkeypatch.setattr(R.PulseAligner, "align", _boom)
        state = self._state(hasTransmittedShiftValue=10, hasReflectedShiftValue=-5)
        R._align(state)  # must not raise
        assert state.time_vector is not None

    def test_missing_stored_shift_is_refused(self):
        state = self._state(hasReflectedShiftValue=-5)
        with pytest.raises(ValueError, match="refusing to re-run"):
            R._align(state)

    def test_no_time_base_is_refused(self):
        """Neither a measurable raw column nor a stored interval."""
        state = self._state(hasTransmittedShiftValue=10)
        state.sampling_interval = None
        state.raw_dt_ms = None
        with pytest.raises(ValueError, match="no usable time base"):
            R._align(state)

    def test_time_axis_spans_sampling_interval_times_length(self):
        state = self._state(hasTransmittedShiftValue=0, hasReflectedShiftValue=0)
        R._align(state)
        # The axis is `arange(n) * dt`, so n samples span (n-1) intervals:
        # 64 samples at 13 μs (0.013 ms) → 0.819 ms, not 0.832.
        span = state.time_vector.max() - state.time_vector.min()
        assert span == pytest.approx(63 * 0.013, rel=1e-6)

    def test_time_axis_step_matches_sampling_interval(self):
        state = self._state(hasTransmittedShiftValue=0, hasReflectedShiftValue=0)
        R._align(state)
        steps = np.diff(state.time_vector)
        # μs → ms: the aligner works in milliseconds.
        assert np.allclose(steps, 0.013, rtol=1e-9)

    def test_elastic_drops_the_reflected_channel(self):
        state = self._state(hasTransmittedShiftValue=1)
        state.is_elastic = True
        R._align(state)
        assert 'reflected' not in state.aligned_pulses


# ============================================================================
# Reproducibility gate
# ============================================================================

class TestCompareToExisting:
    """Every shared column is compared, and undecidable never reads as pass."""

    def _write(self, path: Path, **columns) -> Path:
        pd.DataFrame(columns).to_csv(path, index=False)
        return path

    def test_identical_data_agrees_on_every_column(self, tmp_path):
        cols = {"stress_1w": [100.0, 200.0], "strain_1w": [1.0, 2.0]}
        ref = self._write(tmp_path / "ref.csv", **cols)
        report = R.compare_to_existing(pd.DataFrame(cols), ref)
        assert report.decided
        assert report.max_error == pytest.approx(0.0)
        assert set(report.per_column) == {"stress_1w", "strain_1w"}
        assert report.drifted() == {}

    def test_reports_per_column_error(self, tmp_path):
        ref = self._write(
            tmp_path / "ref.csv", stress_1w=[100.0, 200.0], strain_1w=[1.0, 2.0],
        )
        frame = pd.DataFrame({"stress_1w": [101.0, 200.0], "strain_1w": [1.0, 2.2]})
        report = R.compare_to_existing(frame, ref)
        # Normalised by the column peak: 1.0/200 and 0.2/2.0.
        assert report.per_column["stress_1w"] == pytest.approx(0.005)
        assert report.per_column["strain_1w"] == pytest.approx(0.1)

    def test_drift_outside_the_headline_column_is_caught(self, tmp_path):
        """The regression this replaced: only `stress_1w` was ever checked."""
        ref = self._write(
            tmp_path / "ref.csv", stress_1w=[100.0], strain_rate_1w=[500.0],
        )
        frame = pd.DataFrame({"stress_1w": [100.0], "strain_rate_1w": [900.0]})
        report = R.compare_to_existing(frame, ref)
        assert report.worst_column == "strain_rate_1w"
        assert "strain_rate_1w" in report.drifted()

    def test_worst_column_is_the_largest_error(self, tmp_path):
        ref = self._write(tmp_path / "ref.csv", a=[100.0], b=[100.0])
        frame = pd.DataFrame({"a": [101.0], "b": [150.0]})
        assert R.compare_to_existing(frame, ref).worst_column == "b"

    def test_unreadable_reference_is_undecided(self, tmp_path):
        report = R.compare_to_existing(
            pd.DataFrame({"stress_1w": [1.0]}), tmp_path / "nope.csv",
        )
        assert not report.decided
        assert report.unreadable

    def test_no_shared_columns_is_undecided(self, tmp_path):
        ref = self._write(tmp_path / "ref.csv", other=[1.0])
        report = R.compare_to_existing(pd.DataFrame({"stress_1w": [1.0]}), ref)
        assert not report.decided

    def test_row_count_mismatch_is_undecided(self, tmp_path):
        ref = self._write(tmp_path / "ref.csv", stress_1w=[1.0, 2.0, 3.0])
        report = R.compare_to_existing(
            pd.DataFrame({"stress_1w": [1.0, 2.0]}), ref,
        )
        assert not report.decided
        assert report.length_mismatch == (3, 2)

    def test_undecided_is_distinct_from_agreement(self, tmp_path):
        """The caller reads a clean report as clearance to write."""
        ref = self._write(tmp_path / "ref.csv", other=[1.0])
        report = R.compare_to_existing(pd.DataFrame({"stress_1w": [1.0]}), ref)
        assert report.max_error is None
        assert not report.drifted()      # nothing drifted...
        assert not report.decided        # ...but nothing was checked either

    def test_asymmetric_columns_are_reported(self, tmp_path):
        ref = self._write(tmp_path / "ref.csv", shared=[1.0], gone=[2.0])
        frame = pd.DataFrame({"shared": [1.0], "added": [3.0]})
        report = R.compare_to_existing(frame, ref)
        assert report.only_in_reference == ["gone"]
        assert report.only_in_regenerated == ["added"]

    def test_drifted_respects_tolerance_and_orders_worst_first(self, tmp_path):
        ref = self._write(tmp_path / "ref.csv", a=[100.0], b=[100.0], c=[100.0])
        frame = pd.DataFrame({"a": [100.0], "b": [110.0], "c": [150.0]})
        drifted = R.compare_to_existing(frame, ref).drifted(tolerance=0.05)
        assert list(drifted) == ["c", "b"]


class TestPeakNormalisation:
    """Per-column peak normalisation, not a pointwise relative error.

    These signals start at zero and cross it.  A pointwise ``|a-b|/|a|``
    reports 1.0 wherever the reference is small and the regenerated value
    is 0, and ~1e308 beside a denormal — real drift then hides behind
    noise from the quiet part of the trace.  Observed for real on
    DYNML-SS316-0040, where a genuine 3.7% strain difference was reported
    as 1.0 and a displacement difference as 9e307.
    """

    def test_error_is_scaled_by_the_reference_peak(self):
        a = np.array([0.0, 100.0])
        b = np.array([0.0, 90.0])
        assert R._max_rel_error(a, b) == pytest.approx(0.1)

    def test_a_zero_baseline_does_not_explode(self):
        """The failure mode this replaced: tiny reference, nonzero result."""
        a = np.array([1e-300, 1.0])
        b = np.array([0.0, 1.0])
        assert R._max_rel_error(a, b) < 1e-6

    def test_a_zero_sample_against_nonzero_is_not_reported_as_total(self):
        a = np.array([0.0, 1.0, 2.0])
        b = np.array([0.05, 1.0, 2.0])
        # 0.05 against a peak of 2.0 is 2.5%, not 100%.
        assert R._max_rel_error(a, b) == pytest.approx(0.025)

    def test_all_zero_reference_agrees_with_zeros(self):
        zeros = np.zeros(4)
        assert R._max_rel_error(zeros, zeros.copy()) == 0.0

    def test_all_zero_reference_disagrees_with_nonzero(self):
        assert R._max_rel_error(np.zeros(4), np.array([0.0, 1.0, 0.0, 0.0])) \
            == float("inf")


class TestNaNSemantics:
    """NaN is data here — derived columns legitimately produce it."""

    def test_matching_nan_positions_agree(self):
        a = np.array([1.0, np.nan, 3.0])
        assert R._max_rel_error(a, a.copy()) == 0.0

    def test_one_sided_nan_is_infinite_error(self):
        a = np.array([1.0, np.nan, 3.0])
        b = np.array([1.0, 2.0, 3.0])
        assert R._max_rel_error(a, b) == float("inf")

    def test_all_nan_columns_agree(self):
        a = np.array([np.nan, np.nan])
        assert R._max_rel_error(a, a.copy()) == 0.0


class TestTimeBaseResolution:
    """The raw time column is ground truth, not `dyn:hasSamplingInterval`.

    Regression: DYNML-SS316-0040's TTL records 13 MicroSEC against a raw
    spacing of 1.2e-05 ms — a 1083x disagreement.  Trusting the literal
    inflated every time-integrated column by ~1000x (strain peaked at 272.9
    instead of 0.25) while stress and strain *rate*, which do not integrate
    over dt, matched exactly.  That asymmetry is why it hid.
    """

    def _raw(self, dt, n=8, column="time"):
        return pd.DataFrame({
            column: np.arange(n) * dt,
            "incident": np.zeros(n),
        })

    def test_measures_dt_from_the_raw_column(self):
        raw = self._raw(1.2e-05)
        assert R.measure_raw_dt_ms(raw, "time", None) == pytest.approx(1.2e-05)

    @pytest.mark.parametrize("unit,factor", [
        ("MilliSEC", 1.0), ("MicroSEC", 1e-3), ("SEC", 1e3), ("NanoSEC", 1e-6),
    ])
    def test_converts_declared_unit_to_milliseconds(self, unit, factor):
        raw = self._raw(2.0)
        measured = R.measure_raw_dt_ms(
            raw, "time", f"https://dynamat.utep.edu/ontology#{unit}",
        )
        assert measured == pytest.approx(2.0 * factor)

    def test_unknown_unit_falls_back_to_milliseconds(self):
        raw = self._raw(2.0)
        assert R.measure_raw_dt_ms(raw, "time", "urn:bogus#Furlong") \
            == pytest.approx(2.0)

    def test_missing_column_measures_nothing(self):
        assert R.measure_raw_dt_ms(self._raw(1.0), "absent", None) is None

    def test_single_sample_measures_nothing(self):
        assert R.measure_raw_dt_ms(self._raw(1.0, n=1), "time", None) is None

    def test_measured_wins_over_a_disagreeing_stored_value(self):
        state = R.RegenState()
        state.raw_dt_ms = 1.2e-05
        state.sampling_interval = 13.0          # μs → 0.013 ms, 1083x out
        assert R._resolve_dt_ms(state) == pytest.approx(1.2e-05)

    def test_agreeing_values_resolve_to_the_measurement(self):
        state = R.RegenState()
        state.raw_dt_ms = 0.013
        state.sampling_interval = 13.0          # μs → 0.013 ms — agrees
        assert R._resolve_dt_ms(state) == pytest.approx(0.013)

    def test_falls_back_to_stored_when_raw_is_unmeasurable(self):
        state = R.RegenState()
        state.raw_dt_ms = None
        state.sampling_interval = 13.0
        assert R._resolve_dt_ms(state) == pytest.approx(0.013)

    def test_no_time_base_at_all_is_refused(self):
        state = R.RegenState()
        state.raw_dt_ms = None
        state.sampling_interval = None
        with pytest.raises(ValueError, match="no usable time base"):
            R._resolve_dt_ms(state)


class TestDiscoverSpecimens:

    def test_only_folders_with_a_test_ttl(self, tmp_path):
        (tmp_path / "DYNML-A-0001").mkdir()
        (tmp_path / "DYNML-A-0001" / "X_SHPBTest.ttl").touch()
        (tmp_path / "DYNML-A-0002").mkdir()          # no TTL
        (tmp_path / "loose_file.ttl").touch()        # not a folder
        assert R.discover_specimens(tmp_path) == ["DYNML-A-0001"]

    def test_missing_root_is_empty_not_an_error(self, tmp_path):
        assert R.discover_specimens(tmp_path / "nope") == []

    def test_result_is_sorted(self, tmp_path):
        for name in ("DYNML-C-0003", "DYNML-A-0001", "DYNML-B-0002"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "X_SHPBTest.ttl").touch()
        assert R.discover_specimens(tmp_path) == [
            "DYNML-A-0001", "DYNML-B-0002", "DYNML-C-0003",
        ]


# ============================================================================
# Skip paths — a bad specimen reports, never raises
# ============================================================================

class TestSkipPaths:

    def test_missing_specimen_folder(self, tmp_path):
        result = R.regenerate_specimen(
            "NOPE-0001", ontology_manager=None, specimens_dir=tmp_path,
        )
        assert not result.ok
        assert "not found" in result.skipped

    def test_no_test_ttl(self, tmp_path):
        (tmp_path / "DYNML-X-0001").mkdir()
        result = R.regenerate_specimen(
            "DYNML-X-0001", ontology_manager=None, specimens_dir=tmp_path,
        )
        assert not result.ok
        assert "no SHPB test TTL" in result.skipped

    def test_result_ok_property_tracks_skipped(self):
        assert R.RegenerateResult(specimen_id="a").ok
        assert not R.RegenerateResult(specimen_id="a", skipped="because").ok

    def test_dry_run_writes_nothing(self, tmp_path):
        """A skip must never leave a partial processed/ behind."""
        (tmp_path / "DYNML-X-0001").mkdir()
        R.regenerate_specimen(
            "DYNML-X-0001", ontology_manager=None, specimens_dir=tmp_path,
        )
        assert not (tmp_path / "DYNML-X-0001" / "processed").exists()
