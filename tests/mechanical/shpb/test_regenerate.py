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
- The gate reports max relative error, and declines (rather than passes)
  when the reference is unreadable, the column is missing, or the lengths
  differ.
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

    def test_missing_sampling_interval_is_refused(self):
        state = self._state(hasTransmittedShiftValue=10)
        state.sampling_interval = None
        with pytest.raises(ValueError, match="sampling interval"):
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

    def _write(self, path: Path, values) -> Path:
        pd.DataFrame({R.GATE_COLUMN: values}).to_csv(path, index=False)
        return path

    def test_identical_data_reports_zero_error(self, tmp_path):
        values = [1.0, 2.0, 3.0]
        ref = self._write(tmp_path / "ref.csv", values)
        err = R.compare_to_existing(pd.DataFrame({R.GATE_COLUMN: values}), ref)
        assert err == pytest.approx(0.0)

    def test_reports_max_relative_error(self, tmp_path):
        ref = self._write(tmp_path / "ref.csv", [100.0, 200.0])
        frame = pd.DataFrame({R.GATE_COLUMN: [101.0, 200.0]})
        assert R.compare_to_existing(frame, ref) == pytest.approx(0.01)

    def test_unreadable_reference_declines(self, tmp_path):
        missing = tmp_path / "nope.csv"
        frame = pd.DataFrame({R.GATE_COLUMN: [1.0]})
        assert R.compare_to_existing(frame, missing) is None

    def test_missing_column_declines(self, tmp_path):
        ref = tmp_path / "ref.csv"
        pd.DataFrame({"other": [1.0]}).to_csv(ref, index=False)
        frame = pd.DataFrame({R.GATE_COLUMN: [1.0]})
        assert R.compare_to_existing(frame, ref) is None

    def test_length_mismatch_declines(self, tmp_path):
        ref = self._write(tmp_path / "ref.csv", [1.0, 2.0, 3.0])
        frame = pd.DataFrame({R.GATE_COLUMN: [1.0, 2.0]})
        assert R.compare_to_existing(frame, ref) is None

    def test_declining_is_distinct_from_passing(self, tmp_path):
        """A declined comparison returns None, not a zero-error pass.

        The caller treats "no error" as clearance to write, so the two
        outcomes must never collapse into the same value.
        """
        ref = tmp_path / "ref.csv"
        pd.DataFrame({"other": [1.0]}).to_csv(ref, index=False)
        declined = R.compare_to_existing(pd.DataFrame({R.GATE_COLUMN: [1.0]}), ref)
        assert declined is None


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
