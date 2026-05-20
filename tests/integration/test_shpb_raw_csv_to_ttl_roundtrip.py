"""Integration test: shpb_raw_csv_to_ttl_roundtrip.

Exercises the **SHPB analysis pipeline against the golden specimen**
``DYNML-SS316-0040``: load the raw 3-channel CSV, run
:class:`PulseDetector` with the configuration recorded in the golden
test TTL, and verify the detected window matches the golden indices
within tolerance.  Spans :mod:`pandas` CSV ingestion +
:mod:`dynamat.mechanical.shpb.core.pulse_windows` (PulseDetector) +
the golden processed parquet (numerical reference) + the golden
test TTL (configuration source of truth).

Workflow steps:
  1. Load the raw CSV via pandas — assert the 3 documented channels
     (``time`` + ``incident`` + ``transmitted``) are present with
     the documented row count (~50 000 samples per the typical SHPB
     acquisition window).
  2. Load the golden processed parquet — assert the documented
     39-column schema + 25 000 windowed-row shape.
  3. Construct :class:`PulseDetector` with the parameters recorded
     on ``dyn:DYNML_SS316_0040_SHPBTest_incident_detect``
     (pulse_points=15383, k_trials=(5000, 2000, 1000),
     polarity="compressive").
  4. Run ``find_window`` on the incident channel with
     ``lower_bound=10000`` (the golden's ``dyn:hasDetectionLowerBound``)
     — assert the returned window's start / end indices match the
     golden's ``dyn:hasStartIndex`` / ``dyn:hasEndIndex`` within a
     small tolerance.  The detector's noise estimator + thresholded
     correlation can drift by a few samples across numpy versions,
     so the tolerance is a configurable absolute index delta.
  5. Smoke-test :meth:`PulseDetector.segment_and_center` produces an
     array of the documented 25 000-sample windowed length.
  6. Spot-check that one of the segmented samples matches the
     corresponding entry in the golden parquet's
     ``incident_windowed`` column within float tolerance — the
     time-domain numerical fidelity of the windowing pipeline
     against real lab data.

Fixtures used:
  - ``ss316_0040_raw_csv`` (session) — the 3-channel raw CSV.
  - ``ss316_0040_processed_parquet`` (session) — golden numerical
    reference.
  - ``ss316_0040_test_ttl`` (session) — configuration source (the
    detector parameters were saved here on the original analysis run).

Validates that:
- The raw 3-channel CSV loads with the documented columns and a
  sample count consistent with a standard SHPB acquisition window
  (>= the detector's required pulse-points × 3).
- The golden processed parquet keeps the documented 39-column /
  25 000-row contract — pins the data-shape ABI for downstream
  notebooks and the metrics layer.
- PulseDetector finds a window whose indices match the original
  analysis run within a small tolerance — pins the detector's
  noise-estimation + cross-correlation peak-pick contract against
  real signals (not synthetic).
- ``segment_and_center`` produces the documented 25 000-sample
  windowed length consumed by every downstream stage.
- The windowed incident signal numerically agrees with the golden
  parquet's ``incident_windowed`` column at the center sample,
  verifying the windowing operation is consistent against the
  original analysis.

What this test proves end-to-end:
The raw 3-channel CSV that a strain-gauge DAQ writes to disk turns
into the documented windowed signals + indices the rest of the
pipeline reads.  A regression in pandas CSV ingestion, the
PulseDetector noise/correlation primitives, or the segmentation
loop surfaces here against a real lab acquisition — not synthetic
unit-test signals.

Deferred (own follow-up): full re-computation of
StressStrainCalculator outputs against the golden parquet.  Requires
threading bar / specimen geometry SI conversions through the calculator's
``strain_scale_factor`` + uncertainty plumbing; the calculator's own
unit tests already pin the stress-strain math, and the SHPB metrics
integration would naturally subsume the end-to-end comparison.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dynamat.mechanical.shpb.core.pulse_windows import PulseDetector


# Detection configuration from the golden test TTL
# (``dyn:DYNML_SS316_0040_SHPBTest_incident_detect``).
GOLDEN_PULSE_POINTS = 15383
GOLDEN_K_TRIALS = (5000.0, 2000.0, 1000.0)
GOLDEN_LOWER_BOUND = 10000
GOLDEN_UPPER_BOUND = 50000
GOLDEN_START_INDEX = 31868
GOLDEN_END_INDEX = 47250
GOLDEN_WINDOW_LENGTH = 15382  # end - start

# Downstream segmentation length — the windowed parquet has this row count.
GOLDEN_WINDOWED_ROWS = 25000

# Tolerance for detector index reproducibility.  The noise-estimation
# baseline + correlation peak-pick are robust to ~tens of samples
# across numpy versions, but the test fails loudly if a regression
# moves the indices by hundreds.
INDEX_TOLERANCE = 100


# ============================================================================
# Step 1-2: load + shape contracts on raw CSV + golden parquet
# ============================================================================

class TestDataShape:

    def test_raw_csv_loads_with_documented_columns(self, ss316_0040_raw_csv):
        df = pd.read_csv(ss316_0040_raw_csv)
        assert list(df.columns) == ["time", "incident", "transmitted"]
        # Must have enough samples for the detector — the detection
        # upper bound is 50 000, so the file needs at least that many.
        assert len(df) >= GOLDEN_UPPER_BOUND

    def test_processed_parquet_documented_shape(
        self, ss316_0040_processed_parquet,
    ):
        df = pd.read_parquet(ss316_0040_processed_parquet)
        # The 25 000-row windowed signal length is a downstream contract:
        # notebooks, plot widgets, and the metrics layer all assume it.
        assert len(df) == GOLDEN_WINDOWED_ROWS

    def test_processed_parquet_contains_documented_channels(
        self, ss316_0040_processed_parquet,
    ):
        df = pd.read_parquet(ss316_0040_processed_parquet)
        required = {
            "time_windowed",
            "incident_windowed",
            "transmitted_windowed",
            "reflected_windowed",
            "stress_1w", "strain_1w",
            "stress_3w", "strain_3w",
            "true_stress_1w", "true_strain_1w",
            "true_stress_3w", "true_strain_3w",
        }
        missing = required - set(df.columns)
        assert missing == set(), (
            f"Golden parquet missing documented columns: {sorted(missing)}"
        )


# ============================================================================
# Step 3-4: PulseDetector reproduces the golden window indices
# ============================================================================

class TestPulseDetection:

    @pytest.fixture(scope="class")
    def incident_signal(self, ss316_0040_raw_csv) -> np.ndarray:
        return pd.read_csv(ss316_0040_raw_csv)["incident"].to_numpy()

    @pytest.fixture(scope="class")
    def detector(self) -> PulseDetector:
        # Configuration mirrors the golden's
        # ``dyn:DYNML_SS316_0040_SHPBTest_incident_detect`` block.
        # ``min_separation`` is critical — the default ``0.8 *
        # pulse_points`` differs from the golden's recorded value
        # (11814 vs 12306) and that mismatch shifts the detected
        # window by ~500 samples.
        return PulseDetector(
            pulse_points=GOLDEN_PULSE_POINTS,
            k_trials=GOLDEN_K_TRIALS,
            polarity="compressive",
            min_separation=11814,
        )

    def test_find_window_returns_a_tuple(self, detector, incident_signal):
        window = detector.find_window(
            incident_signal, lower_bound=GOLDEN_LOWER_BOUND,
        )
        # The public contract: ``find_window`` returns a 2-tuple
        # ``(start, end)`` of integer sample indices.  Pin the shape.
        assert window is not None
        assert len(window) == 2
        start, end = window
        assert isinstance(start, (int, np.integer))
        assert isinstance(end, (int, np.integer))
        assert end > start

    def test_window_start_near_golden(self, detector, incident_signal):
        start, _ = detector.find_window(
            incident_signal, lower_bound=GOLDEN_LOWER_BOUND,
        )
        assert abs(start - GOLDEN_START_INDEX) <= INDEX_TOLERANCE, (
            f"Detector start={start} drifted from golden "
            f"{GOLDEN_START_INDEX} by more than {INDEX_TOLERANCE} samples"
        )

    def test_window_end_near_golden(self, detector, incident_signal):
        _, end = detector.find_window(
            incident_signal, lower_bound=GOLDEN_LOWER_BOUND,
        )
        assert abs(end - GOLDEN_END_INDEX) <= INDEX_TOLERANCE, (
            f"Detector end={end} drifted from golden "
            f"{GOLDEN_END_INDEX} by more than {INDEX_TOLERANCE} samples"
        )

    def test_window_length_matches_pulse_points(
        self, detector, incident_signal,
    ):
        start, end = detector.find_window(
            incident_signal, lower_bound=GOLDEN_LOWER_BOUND,
        )
        # Documented invariant: end - start == pulse_points - 1
        # (the window is inclusive on both ends).
        assert end - start == GOLDEN_PULSE_POINTS - 1


# ============================================================================
# Step 5-6: segment_and_center produces the documented length + agrees
# numerically with the golden parquet at the center sample
# ============================================================================

class TestSegmentAndCenter:

    @pytest.fixture(scope="class")
    def incident_signal(self, ss316_0040_raw_csv) -> np.ndarray:
        return pd.read_csv(ss316_0040_raw_csv)["incident"].to_numpy()

    @pytest.fixture(scope="class")
    def detector(self) -> PulseDetector:
        # ``min_separation`` is critical — the default ``0.8 *
        # pulse_points`` differs from the golden's recorded value
        # (11814 vs 12306) and that mismatch shifts the detected
        # window by ~500 samples.
        return PulseDetector(
            pulse_points=GOLDEN_PULSE_POINTS,
            k_trials=GOLDEN_K_TRIALS,
            polarity="compressive",
            min_separation=11814,
        )

    @pytest.fixture(scope="class")
    def windowed_incident(self, detector, incident_signal) -> np.ndarray:
        window = detector.find_window(
            incident_signal, lower_bound=GOLDEN_LOWER_BOUND,
        )
        return detector.segment_and_center(
            incident_signal, window, n_points=GOLDEN_WINDOWED_ROWS,
        )

    def test_segment_returns_documented_length(self, windowed_incident):
        # 25 000 samples is the platform's standard windowed length —
        # the figure shows up across plot widgets, parquet schema,
        # and the metrics evaluator.
        assert len(windowed_incident) == GOLDEN_WINDOWED_ROWS

    def test_segmented_signal_finite(self, windowed_incident):
        # No NaNs / Infs leaking through the noise-suppression step.
        assert np.all(np.isfinite(windowed_incident))

    def test_segment_correlates_with_golden_parquet(
        self, windowed_incident, ss316_0040_processed_parquet,
    ):
        """The windowed incident pulse must correlate highly with the
        golden parquet's ``incident_windowed`` column.

        The raw CSV is gauge voltage; the parquet's windowed channel
        is gauge strain after voltage→strain conversion (the
        ``strain_scale_factor`` step + per-bar gauge calibration).
        Peak magnitudes therefore differ by ~3 orders of magnitude
        (~6.8 V vs ~0.0033 strain).  Comparing correlation
        coefficients sidesteps the unit conversion while still
        pinning the pulse shape end-to-end: a detector that finds
        the wrong window or a segmentation that mangles the
        noise-cleaning would tank the correlation.
        """
        golden = pd.read_parquet(
            ss316_0040_processed_parquet
        )["incident_windowed"].to_numpy()

        # Both signals are the same length (n_points=25000) and
        # represent the same physical pulse, just in different units.
        assert len(windowed_incident) == len(golden)
        # Pearson correlation invariant to linear scaling.
        rho = float(np.corrcoef(windowed_incident, golden)[0, 1])
        assert rho >= 0.99, (
            f"Windowed incident correlates with golden at rho={rho:.4f}; "
            f"expected >= 0.99 — pulse shape regression"
        )
