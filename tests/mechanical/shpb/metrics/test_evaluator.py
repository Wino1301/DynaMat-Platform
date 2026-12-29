"""Unit tests for dynamat.mechanical.shpb.metrics.evaluator module.

Pins the two orchestration entry points:

- :func:`evaluate_all` — full 8-stage pipeline; early-abort on Stage 0
  critical failure, science-window computation between Stages 3 and 4,
  Stage 7 always run.
- :func:`evaluate_elastic` — reduced pipeline (Stage 0, 1, 2-partial,
  6-partial, 8); science_window always None;
  evaluation_stages_completed fixed at 3.

The evaluators have ~50 args; tests use minimal happy-path inputs to
exercise stage orchestration rather than per-stage logic (already
covered by the per-stage tests).

Validates that:
- evaluate_all returns MetricsResult with expected metric names from
  every stage.
- Stage 0 critical failure (SCD > 0) skips Stages 1, 3, 4, 5, 6.
- The result holds no label (they left on 2026-12-28).
- Stage 7 runs only when final_length / final_diameter provided.
- evaluate_elastic: science_window=None, evaluation_stages_completed=3.
- evaluate_elastic critical failure path skips Stages 1 and 6.
"""

from pathlib import Path

import dataclasses

import numpy as np

import dynamat.ontology
import pytest

from dynamat.mechanical.shpb.metrics.evaluator import (
    evaluate_all,
    evaluate_elastic,
)
from dynamat.mechanical.shpb.metrics.dataclasses import MetricsResult


# ============================================================================
# Helper to construct minimal happy-path inputs
# ============================================================================

def _make_full_inputs(n=1000, pulse_start=200, pulse_end=800,
                      with_clipping=False, final_dims=True):
    """Build a minimal evaluate_all kwargs dict for happy-path testing."""
    rng = np.random.default_rng(0)

    # Build a sine-pulse-shaped signal inside the active window
    pulse = np.zeros(n)
    pulse[pulse_start:pulse_end] = np.sin(
        np.linspace(0, np.pi, pulse_end - pulse_start)
    ) * 0.001  # peak 1e-3 strain

    raw_signals = {
        "incident": pulse + rng.normal(0, 1e-6, n),
        "reflected": -pulse + rng.normal(0, 1e-6, n),
        "transmitted": 0.8 * pulse + rng.normal(0, 1e-6, n),
    }
    if with_clipping:
        # Pin 10 samples to +10V to trigger ADC clipping
        raw_signals["incident"][500:510] = 10.0

    time = np.arange(n) * 1e-7

    inputs = dict(
        raw_signals=raw_signals,
        time=time,
        sampling_interval=1e-7,
        specimen_length=5e-3,
        specimen_diameter=5e-3,
        specimen_density=7800.0,
        specimen_wave_speed=5000.0,
        specimen_elastic_modulus=200e9,
        specimen_poissons_ratio=0.33,
        specimen_specific_heat=500.0,
        bar_diameter=0.012,
        bar_wave_speed=5000.0,
        bar_elastic_modulus=200e9,
        bar_density=7800.0,
        bar_area=1.131e-4,
        specimen_area=1.96e-5,
        striker_length=0.3,
        gauge_to_specimen=1.0,
        gauge_to_free_end=1.5,
        aligned_incident=raw_signals["incident"],
        aligned_reflected=raw_signals["reflected"],
        aligned_transmitted=raw_signals["transmitted"],
        stress_1w=np.abs(raw_signals["transmitted"]) * 1e9,
        stress_3w=np.abs(raw_signals["transmitted"]) * 1e9,
        strain_1w=np.cumsum(raw_signals["reflected"]) * 1e-7,
        strain_3w=np.cumsum(raw_signals["reflected"]) * 1e-7,
        strain_rate_1w=np.full(n, 1000.0),
        strain_rate_3w=np.full(n, 1000.0),
        bar_force_1w=np.zeros(n),
        bar_force_3w=np.zeros(n),
        pulse_start_idx=pulse_start,
        pulse_end_idx=pulse_end,
        adc_full_scale=10.0,
        adc_bits=16,
    )
    if final_dims:
        inputs["final_length"] = 4e-3
        inputs["final_diameter"] = 5.59e-3
    return inputs


# ============================================================================
# evaluate_all — happy path
# ============================================================================

class TestTailTruncationFrame:
    """``TailTruncation`` reads where the analysed transmitted trace ends.

    Not at ``front_idx + pulse_points`` (front + 2L/C): a shaped pulse is
    still loading there, which failed all 145 aligned corpus tests.
    """

    def test_reads_the_trace_end_not_the_pulse_window_end(self):
        inputs = _make_full_inputs()
        trs = np.zeros_like(inputs["aligned_transmitted"])
        trs[100:900] = -1.0                       # loads past pulse_end, unloads in the trace
        inputs["aligned_transmitted"] = trs
        result = evaluate_all(**inputs)
        assert result.metrics["TailTruncation"].value == pytest.approx(0.0)

    def test_cut_pulse_fails(self):
        inputs = _make_full_inputs()
        trs = np.zeros_like(inputs["aligned_transmitted"])
        trs[100:] = -1.0                          # still loaded where the trace ends
        inputs["aligned_transmitted"] = trs
        result = evaluate_all(**inputs)
        assert result.metrics["TailTruncation"].tier == "Failed"

    def test_transmitted_end_idx_excludes_the_shift_fill(self):
        inputs = _make_full_inputs()
        trs = np.zeros_like(inputs["aligned_transmitted"])
        trs[100:-50] = -1.0                       # cut, then 50 samples of shift fill
        inputs["aligned_transmitted"] = trs
        assert evaluate_all(**inputs).metrics["TailTruncation"].tier == "Pass"
        inputs["transmitted_end_idx"] = len(trs) - 51
        assert evaluate_all(**inputs).metrics["TailTruncation"].tier == "Failed"


class TestEvaluateAllHappyPath:
    def test_returns_metrics_result(self):
        result = evaluate_all(**_make_full_inputs())
        assert isinstance(result, MetricsResult)

    def test_no_critical_failure_on_clean_signals(self):
        result = evaluate_all(**_make_full_inputs())
        assert result.critical_failure is False

    def test_stage_0_metrics_present(self):
        result = evaluate_all(**_make_full_inputs())
        assert "SCD" in result.metrics
        assert "PSC" in result.metrics

    def test_stage_1_metrics_present(self):
        result = evaluate_all(**_make_full_inputs())
        assert "BQI_offset" in result.metrics
        assert "BQI_drift" in result.metrics
        assert "FSR_inc" in result.metrics

    def test_stage_2_metrics_present(self):
        result = evaluate_all(**_make_full_inputs())
        assert "GDI" in result.metrics
        assert "IMR" in result.metrics
        assert "SRI" in result.metrics
        assert "DSI" in result.metrics
        assert "DSI_trs" in result.metrics

    def test_stage_3_metrics_present(self):
        result = evaluate_all(**_make_full_inputs())
        assert "T_eq" in result.metrics
        assert "IOD" in result.metrics
        assert "EYR" in result.metrics
        assert "REI" in result.metrics
        assert "VCI_vel" in result.metrics

    def test_stage_4_metrics_present(self):
        result = evaluate_all(**_make_full_inputs())
        assert "FBC_Plateau" in result.metrics
        assert "SRCV" in result.metrics
        assert "CCC" in result.metrics

    def test_stage_5_metrics_present(self):
        result = evaluate_all(**_make_full_inputs())
        assert "E_bal" in result.metrics
        assert "MCI" in result.metrics
        assert "EAE" in result.metrics
        assert "KEI" in result.metrics

    def test_stage_6_metrics_present(self):
        result = evaluate_all(**_make_full_inputs())
        assert "SNR_trs" in result.metrics
        assert "TailTruncation" in result.metrics
        assert "ATR" in result.metrics

    def test_stage_7_metrics_present_with_final_dims(self):
        result = evaluate_all(**_make_full_inputs(final_dims=True))
        assert "VCI" in result.metrics
        assert "BI" in result.metrics
        assert "SVC" in result.metrics

    def test_stages_completed_eight(self):
        result = evaluate_all(**_make_full_inputs())
        assert result.evaluation_stages_completed == 8

    def test_science_window_computed(self):
        result = evaluate_all(**_make_full_inputs())
        assert result.science_window is not None

    def test_no_label_on_the_result(self):
        result = evaluate_all(**_make_full_inputs())
        assert not [f.name for f in dataclasses.fields(result) if "annotation" in f.name]


# ============================================================================
# evaluate_all — critical failure path
# ============================================================================

class TestEvaluateAllCriticalFailure:
    def test_clipped_signal_sets_critical_failure(self):
        result = evaluate_all(**_make_full_inputs(with_clipping=True))
        assert result.critical_failure is True

    def test_stage_2_still_runs_on_critical_failure(self):
        # Stage 2 is "always computable" per the docstring
        result = evaluate_all(**_make_full_inputs(with_clipping=True))
        assert "GDI" in result.metrics

    def test_stage_7_still_runs_on_critical_failure(self):
        # Stage 7 also runs (post-test dims independent of signal)
        result = evaluate_all(**_make_full_inputs(with_clipping=True))
        assert "VCI" in result.metrics
        assert "BI" in result.metrics

    def test_science_window_none_on_critical_failure(self):
        result = evaluate_all(**_make_full_inputs(with_clipping=True))
        assert result.science_window is None


# ============================================================================
# evaluate_all — Stage 7 dependency on final dims
# ============================================================================

class TestStage7Optional:
    def test_vci_skipped_without_final_dims(self):
        result = evaluate_all(**_make_full_inputs(final_dims=False))
        vci = result.metrics.get("VCI")
        assert vci is not None
        assert vci.skipped is True


# ============================================================================
# evaluate_elastic
# ============================================================================

def _elastic_inputs(n=1000, pulse_start=200, pulse_end=800, with_clipping=False):
    rng = np.random.default_rng(0)
    pulse = np.zeros(n)
    pulse[pulse_start:pulse_end] = np.sin(
        np.linspace(0, np.pi, pulse_end - pulse_start)
    ) * 0.001
    raw_signals = {
        "incident": pulse + rng.normal(0, 1e-6, n),
        "transmitted": 0.95 * pulse + rng.normal(0, 1e-6, n),
        "reflected": rng.normal(0, 1e-6, n),
    }
    if with_clipping:
        raw_signals["incident"][500:510] = 10.0
    return dict(
        raw_signals=raw_signals,
        time=np.arange(n) * 1e-7,
        aligned_incident=raw_signals["incident"],
        aligned_transmitted=raw_signals["transmitted"],
        bar_diameter=0.012,
        bar_wave_speed=5000.0,
        striker_length=0.3,
        gauge_to_specimen=1.0,
        pulse_start_idx=pulse_start,
        pulse_end_idx=pulse_end,
        adc_full_scale=10.0,
        adc_bits=16,
    )


class TestEvaluateElastic:
    def test_returns_metrics_result(self):
        result = evaluate_elastic(**_elastic_inputs())
        assert isinstance(result, MetricsResult)

    def test_science_window_always_none(self):
        result = evaluate_elastic(**_elastic_inputs())
        assert result.science_window is None

    def test_stages_completed_fixed_at_3(self):
        result = evaluate_elastic(**_elastic_inputs())
        assert result.evaluation_stages_completed == 3

    def test_stage_0_metrics_present(self):
        result = evaluate_elastic(**_elastic_inputs())
        assert "SCD" in result.metrics
        assert "PSC" in result.metrics

    def test_stage_2_dispersion_and_tc(self):
        result = evaluate_elastic(**_elastic_inputs())
        assert "DSI" in result.metrics
        assert "DSI_trs" in result.metrics
        assert "TC" in result.metrics

    def test_stage_6_snr_present_on_clean(self):
        result = evaluate_elastic(**_elastic_inputs())
        assert "SNR_trs" in result.metrics

    def test_critical_failure_skips_stage_1(self):
        result = evaluate_elastic(**_elastic_inputs(with_clipping=True))
        assert result.critical_failure is True
        # Stage 1 not run on critical failure
        assert "BQI_offset" not in result.metrics

    def test_critical_failure_skips_stage_6(self):
        result = evaluate_elastic(**_elastic_inputs(with_clipping=True))
        assert "SNR_trs" not in result.metrics

    def test_stage_2_still_runs_on_critical_failure(self):
        result = evaluate_elastic(**_elastic_inputs(with_clipping=True))
        assert "DSI" in result.metrics
        assert "TC" in result.metrics


# ---------------------------------------------------------------------------
# Metric / stage counts — the numbers stated once in
# ontology/class_individuals/metrics_individuals.ttl and quoted by the
# READMEs, module docstrings and the results page (review finding H11)
# ---------------------------------------------------------------------------

_INDIVIDUALS_TTL = (
    Path(dynamat.ontology.__file__).parent
    / "class_individuals" / "metrics_individuals.ttl"
)


def _declared_metric_names() -> set[str]:
    from rdflib import Graph, Namespace, RDF
    dqv = Namespace("http://www.w3.org/ns/dqv#")
    # data= rather than a path string: rdflib reads "D:\..." as a URL scheme.
    g = Graph().parse(data=_INDIVIDUALS_TTL.read_text(encoding="utf-8"), format="turtle")
    return {str(m).rsplit("#Metric_", 1)[1] for m in g.subjects(RDF.type, dqv.Metric)}


class TestMetricCounts:
    """Pin the counts the individuals-file header states.

    41 ``dqv:Metric`` individuals; ``evaluate_all`` emits every one but
    ``TC`` (40), ``evaluate_elastic`` emits 11 (``TC`` plus 10 shared);
    Stages 0-7 score, so the full pipeline's
    highest-stage counter is 8.
    """

    def test_41_metric_individuals(self):
        assert len(_declared_metric_names()) == 41

    def test_evaluate_all_emits_every_individual_but_tc(self):
        result = evaluate_all(**_make_full_inputs(final_dims=True))
        assert set(result.metrics) == _declared_metric_names() - {"TC"}
        assert len(result.metrics) == 40
        assert result.evaluation_stages_completed == 8

    def test_evaluate_elastic_emits_eleven(self):
        result = evaluate_elastic(**_elastic_inputs())
        emitted = set(result.metrics)
        assert len(emitted) == 11
        assert "TC" in emitted
        assert emitted <= _declared_metric_names()

    def test_no_metric_key_without_an_individual(self):
        full = evaluate_all(**_make_full_inputs(final_dims=True))
        elastic = evaluate_elastic(**_elastic_inputs())
        assert set(full.metrics) | set(elastic.metrics) == _declared_metric_names()


# ============================================================================
# The response end (response_end_idx, dyn:hasResponseEndIndex, 2026-12-10)
# ============================================================================

class TestResponseEnd:
    """Every aligned-frame metric reads up to the response end; TailTruncation the whole trace."""

    def test_science_window_keeps_its_fractions_and_ends_at_the_cut(self):
        inputs = _make_full_inputs()
        result = evaluate_all(**inputs, response_end_idx=650)
        assert (result.science_window.start_idx, result.science_window.end_idx) == (290, 650)

    def test_the_curves_are_read_up_to_the_cut(self):
        inputs = _make_full_inputs()
        strain = np.linspace(0.0, 0.2, len(inputs["strain_1w"]))
        inputs["strain_1w"] = strain
        full = evaluate_all(**inputs)
        cut = evaluate_all(**inputs, response_end_idx=500)
        # SVC compares the curve's last strain with the post-test one
        assert full.metrics["SVC"].value != pytest.approx(cut.metrics["SVC"].value)
        reference = evaluate_all(**{**inputs, **{k: inputs[k][:500] for k in (
            "time", "aligned_incident", "aligned_reflected", "aligned_transmitted", "stress_1w",
            "stress_3w", "strain_1w", "strain_3w", "strain_rate_1w", "strain_rate_3w",
            "bar_force_1w", "bar_force_3w")}, "pulse_end_idx": 500},
            transmitted_end_idx=len(inputs["aligned_transmitted"]) - 1)
        assert cut.metrics["SVC"].value == pytest.approx(reference.metrics["SVC"].value)

    def test_tail_truncation_reads_the_whole_trace(self):
        inputs = _make_full_inputs()
        trs = np.zeros_like(inputs["aligned_transmitted"])
        trs[100:900] = -1.0                       # loaded at the cut, unloaded where the trace ends
        inputs["aligned_transmitted"] = trs
        assert evaluate_all(**inputs, response_end_idx=500).metrics["TailTruncation"].value \
            == pytest.approx(0.0)
        trs[100:] = -1.0                          # the segment itself cut the pulse
        assert evaluate_all(**inputs, response_end_idx=500).metrics["TailTruncation"].tier == "Failed"

    def test_none_is_the_whole_segment(self):
        inputs = _make_full_inputs()
        a, b = evaluate_all(**inputs), evaluate_all(**inputs, response_end_idx=None)
        assert a.science_window.end_idx == b.science_window.end_idx
        assert a.metrics["SVC"].value == pytest.approx(b.metrics["SVC"].value)


# ============================================================================
# The samples each measurement was computed from (MetricValue.window, H49)
# ============================================================================

_DYN_NS = "https://dynamat.utep.edu/ontology#"


def _declared_index_spaces() -> dict[str, str]:
    """``{metric name: index space local name}`` from metrics_individuals.ttl."""
    from rdflib import Graph, URIRef
    g = Graph().parse(data=_INDIVIDUALS_TTL.read_text(encoding="utf-8"), format="turtle")
    return {
        str(m).rsplit("#Metric_", 1)[1]: str(space).rsplit("#", 1)[1]
        for m, space in g.subject_objects(URIRef(_DYN_NS + "hasIndexSpace"))
    }


def _window_inputs(n=1000, pulse_start=200, pulse_end=800):
    """Happy-path inputs on which every windowed metric of evaluate_all computes but EYR."""
    inputs = _make_full_inputs(n=n, pulse_start=pulse_start, pulse_end=pulse_end)
    ramp = np.linspace(0.0, 1.0, n)
    shape = np.zeros(n)
    shape[pulse_start:pulse_end] = np.sin(np.linspace(0, np.pi, pulse_end - pulse_start))
    inputs.update(
        stress_1w=shape * 5e8, stress_3w=shape * 5.05e8, strain_1w=ramp * 0.1,
        sed_1w=ramp * 1e6, sed_3w=ramp * 1.01e6,
        power_density_1w=np.full(n, 1e9), power_density_3w=np.full(n, 1.01e9),
        whr_1w=1e9 + 1e7 * np.sin(ramp * 20), whr_3w=1.01e9 + 1e7 * np.sin(ramp * 20),
        output_face_velocity=np.full(n, 5.0), deformation_velocity=np.full(n, 5.0),
        striker_velocity=10.0,
    )
    return inputs


def _windows(result) -> dict:
    return {name: m.window for name, m in result.metrics.items() if not m.skipped}


class TestMeasurementWindows:
    """Each measurement states the samples it read, on the index space its metric declares."""

    def test_window_inputs_compute_every_windowed_metric_but_eyr(self):
        result = evaluate_all(**_window_inputs())
        skipped = {name for name, m in result.metrics.items() if m.skipped}
        assert skipped == {"EYR"}

    def test_a_window_exactly_where_the_metric_declares_an_index_space(self):
        declared = _declared_index_spaces()
        full = _windows(evaluate_all(**_window_inputs()))
        elastic = _windows(evaluate_elastic(**_elastic_inputs()))
        for name, window in {**full, **elastic}.items():
            assert (window is not None) == (name in declared), name
        assert len(declared) == 35
        assert sorted(n for n, s in declared.items() if s == "IndexSpace_RawRecord") == sorted(
            ["SCD", "BQI_offset", "BQI_drift", "FSR_inc", "FSR_ref", "FSR_trs"])

    def test_raw_metrics_read_the_raw_record(self):
        windows = _windows(evaluate_all(**_window_inputs()))
        for name in ("SCD", "FSR_inc", "FSR_ref", "FSR_trs"):
            assert windows[name] == (0, 1000), name
        # the baseline ends at the pulse start, and is at least 100 samples long
        assert windows["BQI_offset"] == windows["BQI_drift"] == (0, 200)
        short = _windows(evaluate_all(**{**_window_inputs(), "pulse_start_idx": 40}))
        assert short["BQI_offset"] == (0, 100)

    def test_science_window_metrics(self):
        result = evaluate_all(**_window_inputs())
        sw = (result.science_window.start_idx, result.science_window.end_idx)
        assert sw == (290, 710)
        windows = _windows(result)
        for name in ("FBC_Plateau", "SRCV", "RPFI_trend", "RPFI_noise", "CCC", "NRMSE",
                     "ISC", "ECC", "PDC", "WHR_CCC", "VDC", "WHR_SNR"):
            assert windows[name] == sw, name

    def test_pulse_window_metrics(self):
        windows = _windows(evaluate_all(**_window_inputs()))
        for name in ("E_bal", "MCI", "EAE", "KEI", "ATR", "CPI"):
            assert windows[name] == (200, 800), name
        # SNR_trs reads its noise before the pulse and its signal in it
        assert windows["SNR_trs"] == (0, 800)

    def test_segment_metrics_read_the_segment_up_to_the_response_end(self):
        windows = _windows(evaluate_all(**_window_inputs(), response_end_idx=650))
        for name in ("DSI", "DSI_trs", "T_eq", "IOD", "REI", "VCI_vel"):
            assert windows[name] == (0, 650), name
        assert windows["E_bal"] == (200, 650)
        assert windows["SVC"] == (649, 650)
        # TailTruncation judges the whole trace, never the cut
        assert windows["TailTruncation"] == (0, 1000)

    def test_eyr_takes_the_range_of_t_eq_and_iod(self, monkeypatch):
        import dynamat.mechanical.shpb.metrics.evaluator as E
        from dynamat.mechanical.shpb.metrics.dataclasses import MetricValue

        def computed(*_args, **_kwargs):
            return MetricValue(name="EYR", value=0.5, unit=None, assessment="X", stage=3, category="C")

        monkeypatch.setattr(E, "calculate_equilibrium_yield_ratio", computed)
        windows = _windows(E.evaluate_all(**_window_inputs(), response_end_idx=650))
        assert windows["EYR"] == (0, 650)

    def test_metrics_from_no_signal_have_none(self):
        windows = _windows(evaluate_all(**_window_inputs()))
        for name in ("PSC", "GDI", "IMR", "SRI", "VCI", "BI"):
            assert windows[name] is None, name

    def test_a_skipped_metric_has_none(self):
        result = evaluate_all(**_make_full_inputs())
        assert result.metrics["CPI"].skipped
        assert result.metrics["CPI"].window is None


class TestElasticWindows:
    """The elastic path: Stage 1 on the raw record, SNR_trs on the aligned segment."""

    @staticmethod
    def _offset_inputs():
        """A raw record 3000 samples long, its pulse at 2000; the aligned segment 1000 long, the pulse at 200."""
        inputs = _elastic_inputs()
        rng = np.random.default_rng(1)
        pulse = np.zeros(3000)
        pulse[2000:2600] = np.sin(np.linspace(0, np.pi, 600)) * 0.001
        inputs["raw_signals"] = {
            "incident": pulse + rng.normal(0, 1e-6, 3000),
            "transmitted": 0.95 * pulse + rng.normal(0, 1e-6, 3000),
        }
        inputs.update(pulse_start_idx=2000, pulse_end_idx=2600)
        return inputs

    def test_snr_reads_the_pulse_on_the_segment(self):
        """Before 2026-12-28 SNR_trs sliced the segment with the raw window, and was skipped."""
        result = evaluate_elastic(**self._offset_inputs(),
                                  segment_pulse_start_idx=200, segment_pulse_end_idx=800)
        snr = result.metrics["SNR_trs"]
        assert not snr.skipped
        assert snr.window == (0, 800)

    def test_snr_without_segment_bounds_reads_the_whole_segment(self):
        result = evaluate_elastic(**self._offset_inputs())
        assert result.metrics["SNR_trs"].window == (0, 1000)

    def test_stage_1_reads_the_raw_record(self):
        windows = _windows(evaluate_elastic(**self._offset_inputs(),
                                            segment_pulse_start_idx=200, segment_pulse_end_idx=800))
        assert windows["BQI_offset"] == (0, 2000)
        assert windows["SCD"] == windows["FSR_inc"] == windows["FSR_trs"] == (0, 3000)
        assert windows["DSI"] == windows["DSI_trs"] == windows["TC"] == (0, 1000)
