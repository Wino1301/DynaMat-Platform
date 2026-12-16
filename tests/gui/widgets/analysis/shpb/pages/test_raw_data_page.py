"""Tests for dynamat.gui.widgets.analysis.shpb.pages.raw_data_page.

``RawDataPage`` wraps :class:`RawDataLoaderWidget` to ingest the
oscilloscope CSV, map columns to ``dyn:DataSeries`` slots, and
capture strain-gauge + DAQ config metadata.

Most of the surface is UI-coupled (loader widget + gauge combos
+ DAQ field group + property display widgets are all built by
``_setup_ui``).  This file covers the pure-logic surface; UI-driven
flows (gauge restore / DAQ restore / validatePage / _build_page_graph)
require the full setup chain and are deferred.

Validates that:
- Module constant ``_SHPB_CLASS_URI`` resolves to the documented
  ``dyn:SHPBCompression`` full URI (the loader's
  ``RawDataLoaderConfig.test_class_uri``).
- Class contracts: REQUIRES is ``("dyn:performedOn",)``; PROVIDES
  carries the 6 documented URIs (DataSeries, two DAQ configs,
  two strain gauges, sampling interval).
- Construction: title 'Load Raw Data', subtitle non-empty.
- ``_compute_sampling_interval_us``:
  - Returns None when ``column_mapping`` lacks a ``"time"`` key.
  - Returns None when the time column is missing from the
    DataFrame.
  - Returns None when the DataFrame is None.
  - Returns None when the time array is too short
    (< 2 samples).
  - Returns None when ``np.median(np.diff(time))`` is ``<= 0``
    (degenerate constant column).
  - Converts ms ``dt`` to μs (``dt_ms * 1e3`` — the documented
    state-storage unit) for a well-formed time column.
  - Operates on at most 1000 samples for performance (the
    documented `df[..][:1000]` slice — verified by passing a
    huge DataFrame).
  - Returns None on any computation error (try/except contract).
- ``_on_data_cleared`` resets every documented state slot
  (raw_df / csv_file_path / column_mapping / unit_mapping /
  sampling_interval / total_samples).
- ``_on_data_loaded``:
  - Copies the supplied DataFrame to ``state.raw_df`` (not the
    same object — protects the loader's internal frame), rounded to
    the decimals the stored raw CSV keeps.
  - Populates ``csv_file_path`` / ``column_mapping`` /
    ``unit_mapping`` / ``total_samples`` from the signal payload.
  - Computes ``state.sampling_interval`` via
    ``_compute_sampling_interval_us``.
  - Builds ``state.raw_file_metadata`` with the documented
    file-shape keys (hasFilePath, hasFileFormat, hasFileSize,
    hasDataPointCount, hasColumnCount).
- Computed sampling interval provenance (finding H9): every
  ``dyn:hasSamplingInterval`` blank node in ``_build_page_graph`` carries
  ``dc:source "Computed"^^xsd:string`` and ``prov:wasGeneratedBy
  dyn:_val_equipment`` (the placeholder the export page renames to the
  test URI; that rename is pinned in ``test_export_page.py``).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rdflib import BNode, Literal, Namespace, URIRef
from rdflib.namespace import XSD

from dynamat.gui.widgets.analysis.shpb.constants import COMPUTED_SOURCE, DYN_NS
from dynamat.gui.widgets.analysis.shpb.pages.raw_data_page import (
    _SHPB_CLASS_URI,
    RawDataPage,
)


@pytest.fixture
def fresh_state():
    return SimpleNamespace(
        specimen_id=None,
        test_id=None,
        csv_file_path=None,
        raw_df=None,
        column_mapping={},
        unit_mapping={},
        sampling_interval=None,
        total_samples=None,
        gauge_mapping={},
        daq_config=None,
        raw_series_uris={},
        raw_file_metadata=None,
    )


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = RawDataPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# Module-level constants
# ============================================================================

class TestModuleConstants:

    def test_shpb_class_uri_full_form(self):
        # Documented full URI consumed by RawDataLoaderConfig.
        assert _SHPB_CLASS_URI == f"{DYN_NS}SHPBCompression"
        # And the documented full-URI form.
        assert _SHPB_CLASS_URI == (
            "https://dynamat.utep.edu/ontology#SHPBCompression"
        )


# ============================================================================
# Class contracts
# ============================================================================

class TestClassContracts:

    def test_requires(self):
        assert RawDataPage.REQUIRES == ("dyn:performedOn",)

    def test_provides(self):
        assert set(RawDataPage.PROVIDES) == {
            "dyn:hasDataSeries",
            "dyn:hasIncidentDAQConfig",
            "dyn:hasTransmissionDAQConfig",
            "dyn:hasIncidentStrainGauge",
            "dyn:hasTransmissionStrainGauge",
            "dyn:hasSamplingInterval",
        }

    def test_provides_count(self):
        # The page owns 6 KG-bridge outputs.
        assert len(RawDataPage.PROVIDES) == 6


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Load Raw Data"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""


# ============================================================================
# DAQ group: ontology defaults
# ============================================================================

class TestDaqDefaults:
    """The DAQ fields open on ``dyn:DAQChannelConfig``'s ``gui:hasDefaultValue``.

    They were hard-coded (10.0 V / 16 bit / -300 mV) in the page; the
    headless SHPB service fills the same values from the same TTL.
    """

    def test_fields_open_on_the_ontology_defaults(
        self, qtbot, fresh_state, ontology_manager, qudt_manager,
    ):
        page = RawDataPage(
            state=fresh_state, ontology_manager=ontology_manager, qudt_manager=qudt_manager,
        )
        qtbot.addWidget(page)
        group = page._create_daq_group("incident")   # keep the Qt parent alive
        full_scale = page._inc_adc_fullscale.getData()
        trigger = page._inc_trigger.getData()
        assert full_scale["value"] == pytest.approx(10.0)
        assert full_scale["unit"].endswith("/V")
        assert page._inc_adc_bits.value() == 16
        assert trigger["value"] == pytest.approx(-300.0)
        assert trigger["unit"].endswith("/MilliV")

    def test_defaults_come_from_the_ontology(self, page, monkeypatch):
        from dynamat.gui.widgets.analysis.shpb.pages import raw_data_page as mod

        monkeypatch.setattr(mod, "class_defaults", lambda _om, _cls: {f"{DYN_NS}hasADCBits": 14})
        group = page._create_daq_group("transmitted")
        assert group is not None and page._tra_adc_bits.value() == 14


# ============================================================================
# _compute_sampling_interval_us
# ============================================================================

class TestComputeSamplingIntervalUs:

    def _make_df(self, time_values, time_col="time"):
        return pd.DataFrame({time_col: time_values})

    def test_returns_none_when_column_mapping_missing_time(self, page):
        df = self._make_df([0.0, 1.0, 2.0])
        result = page._compute_sampling_interval_us(df, {})
        assert result is None

    def test_returns_none_when_time_column_missing_from_df(self, page):
        df = self._make_df([0.0, 1.0, 2.0], time_col="other_col")
        result = page._compute_sampling_interval_us(
            df, {"time": "MISSING_COL"},
        )
        assert result is None

    def test_returns_none_when_df_is_none(self, page):
        assert page._compute_sampling_interval_us(None, {"time": "t"}) is None

    def test_returns_none_when_too_few_samples(self, page):
        df = self._make_df([0.0], time_col="t")
        result = page._compute_sampling_interval_us(df, {"time": "t"})
        assert result is None

    def test_returns_none_when_dt_is_zero(self, page):
        # Constant time column -> diff = 0 -> median = 0 -> None.
        df = self._make_df([5.0, 5.0, 5.0, 5.0], time_col="t")
        result = page._compute_sampling_interval_us(df, {"time": "t"})
        assert result is None

    def test_converts_ms_to_microseconds(self, page):
        # dt = 0.001 ms per sample -> 1.0 μs after the *1e3 conversion.
        df = self._make_df(
            [0.0, 0.001, 0.002, 0.003], time_col="t",
        )
        result = page._compute_sampling_interval_us(df, {"time": "t"})
        assert result == pytest.approx(1.0, rel=1e-6)

    def test_handles_uniform_spacing(self, page):
        # dt = 0.5 ms -> 500 μs.
        df = self._make_df(
            np.linspace(0.0, 5.0, 11), time_col="t",
        )
        result = page._compute_sampling_interval_us(df, {"time": "t"})
        assert result == pytest.approx(500.0, rel=1e-6)

    def test_a_corrupt_tail_is_refused_not_silently_truncated(self, page):
        """Supersedes ``test_uses_at_most_1000_samples``.

        That truncation was itself the defect.  A re-analysed test reads its
        time column back from a ``%.6f`` raw CSV, where a 1.25e-05 ms spacing
        is quantised into an alternating 1.2e-05 / 1.3e-05 dither; ``median``
        over a 1000-sample slice returns whichever side holds one extra
        point, so the persisted interval came out 0.012 or 0.013 μs and never
        0.0125 — a ±4% error in every time-integrated result.

        The estimator now reads the whole column, and the robustness that
        truncation bought is bought instead by cross-checking the precise
        (span) estimator against the robust (median) one.  A record this
        malformed yields no single ``dt``, so it is refused rather than
        guessed at: the caller can fall back, but only if it is told.
        """
        n = 100_000
        good = np.linspace(0.0, 1.0, 1000)      # dt ≈ 1/999 ms
        bad = np.full(n - 1000, 99.9)           # garbage in the tail
        df = self._make_df(np.concatenate([good, bad]), time_col="t")
        assert page._compute_sampling_interval_us(df, {"time": "t"}) is None

    def test_the_whole_column_is_used(self, page):
        """Not just a leading slice — that is what the quantisation exploited."""
        df = self._make_df(np.arange(50_000) * 0.002, time_col="t")
        result = page._compute_sampling_interval_us(df, {"time": "t"})
        assert result == pytest.approx(2.0, rel=1e-9)

    def test_quantised_column_recovers_the_true_interval(self, page):
        """The regression this change exists for.

        A 0.0125 μs spacing written through ``%.6f`` must read back as
        0.0125 μs, not the 0.012 / 0.013 the median returned.
        """
        time_ms = np.round(np.arange(160_004) * 1.25e-05, 6)
        df = self._make_df(time_ms, time_col="t")
        result = page._compute_sampling_interval_us(df, {"time": "t"})
        assert result == pytest.approx(0.0125)
        assert result not in (0.012, 0.013)

    def test_returns_none_on_computation_error(self, page):
        # Non-numeric column -> astype(float) raises -> try/except -> None.
        df = pd.DataFrame({"t": ["a", "b", "c"]})
        result = page._compute_sampling_interval_us(df, {"time": "t"})
        assert result is None


# ============================================================================
# _on_data_cleared
# ============================================================================

class TestOnDataCleared:

    def test_resets_every_documented_slot(self, page, fresh_state):
        # Seed state with non-empty values.
        fresh_state.raw_df = pd.DataFrame({"x": [1, 2]})
        fresh_state.csv_file_path = "/tmp/x.csv"
        fresh_state.column_mapping = {"time": "t"}
        fresh_state.unit_mapping = {"time": {"unit": "u:ms"}}
        fresh_state.sampling_interval = 100.0
        fresh_state.total_samples = 50000

        page._on_data_cleared()

        assert fresh_state.raw_df is None
        assert fresh_state.csv_file_path is None
        assert fresh_state.column_mapping == {}
        assert fresh_state.unit_mapping == {}
        assert fresh_state.sampling_interval is None
        assert fresh_state.total_samples is None


# ============================================================================
# _on_data_loaded
# ============================================================================

class TestOnDataLoaded:

    def _make_payload(self, tmp_path, time_values=None):
        if time_values is None:
            time_values = [0.0, 0.001, 0.002, 0.003]
        df = pd.DataFrame({
            "Time (ms)": time_values,
            "Incident (V)": np.linspace(0.0, 1.0, len(time_values)),
            "Transmitted (V)": np.linspace(0.0, 0.5, len(time_values)),
        })
        # Write a real file so os.path.getsize works.
        csv_path = tmp_path / "raw.csv"
        df.to_csv(csv_path, index=False)
        return {
            "dataframe": df,
            "file_path": str(csv_path),
            "column_mapping": {
                "time": "Time (ms)",
                "incident": "Incident (V)",
                "transmitted": "Transmitted (V)",
            },
            "unit_mapping": {},
            "total_samples": len(df),
        }

    def test_populates_csv_file_path(self, page, fresh_state, tmp_path, monkeypatch):
        # Stub _normalize_units to no-op (depends on _loader._series_mappings).
        monkeypatch.setattr(
            page, "_normalize_units",
            lambda df, cm, um: None,
        )
        payload = self._make_payload(tmp_path)
        page._on_data_loaded(payload)
        assert fresh_state.csv_file_path == payload["file_path"]

    def test_copies_dataframe_to_state(self, page, fresh_state, tmp_path, monkeypatch):
        # _on_data_loaded copies the frame (so the loader's internal
        # frame is protected from downstream mutation).
        monkeypatch.setattr(page, "_normalize_units", lambda df, cm, um: None)
        payload = self._make_payload(tmp_path)
        page._on_data_loaded(payload)
        assert fresh_state.raw_df is not None
        # Equal but not the same object.
        assert fresh_state.raw_df is not payload["dataframe"]
        pd.testing.assert_frame_equal(fresh_state.raw_df, payload["dataframe"])

    @pytest.mark.parametrize("entry", ["_on_data_loaded", "_save_to_state"])
    def test_signals_are_rounded_as_they_are_stored(self, page, fresh_state, tmp_path, monkeypatch, entry):
        """Both ways into the state, as the headless loader does (2026-12-15)."""
        monkeypatch.setattr(page, "_normalize_units", lambda df, cm, um: None)
        payload = self._make_payload(tmp_path)
        if entry == "_on_data_loaded":
            page._on_data_loaded(payload)
        else:
            monkeypatch.setattr(page, "_loader", SimpleNamespace(get_data=lambda: payload), raising=False)
            monkeypatch.setattr(page, "_save_gauge_selection", lambda: None)
            monkeypatch.setattr(page, "_save_daq_config", lambda: None)
            page._save_to_state()
        assert fresh_state.raw_df["Incident (V)"].tolist() == [0.0, 0.333333, 0.666667, 1.0]
        assert payload["dataframe"]["Incident (V)"].iloc[1] == 1 / 3

    def test_populates_column_mapping(self, page, fresh_state, tmp_path, monkeypatch):
        monkeypatch.setattr(page, "_normalize_units", lambda df, cm, um: None)
        payload = self._make_payload(tmp_path)
        page._on_data_loaded(payload)
        assert fresh_state.column_mapping == payload["column_mapping"]

    def test_populates_unit_mapping(self, page, fresh_state, tmp_path, monkeypatch):
        monkeypatch.setattr(page, "_normalize_units", lambda df, cm, um: None)
        payload = self._make_payload(tmp_path)
        payload["unit_mapping"] = {"time": {"unit": "u:ms", "symbol": "ms"}}
        page._on_data_loaded(payload)
        assert fresh_state.unit_mapping == payload["unit_mapping"]

    def test_populates_total_samples(self, page, fresh_state, tmp_path, monkeypatch):
        monkeypatch.setattr(page, "_normalize_units", lambda df, cm, um: None)
        payload = self._make_payload(tmp_path)
        page._on_data_loaded(payload)
        assert fresh_state.total_samples == payload["total_samples"]

    def test_computes_sampling_interval(
        self, page, fresh_state, tmp_path, monkeypatch,
    ):
        monkeypatch.setattr(page, "_normalize_units", lambda df, cm, um: None)
        payload = self._make_payload(
            tmp_path,
            time_values=[0.0, 0.001, 0.002, 0.003, 0.004],  # 1 μs/sample
        )
        page._on_data_loaded(payload)
        assert fresh_state.sampling_interval == pytest.approx(1.0, rel=1e-6)

    def test_builds_raw_file_metadata(
        self, page, fresh_state, tmp_path, monkeypatch,
    ):
        monkeypatch.setattr(page, "_normalize_units", lambda df, cm, um: None)
        payload = self._make_payload(tmp_path)
        page._on_data_loaded(payload)

        meta = fresh_state.raw_file_metadata
        assert meta is not None
        # 5 documented keys.
        assert set(meta.keys()) == {
            f"{DYN_NS}hasFilePath",
            f"{DYN_NS}hasFileFormat",
            f"{DYN_NS}hasFileSize",
            f"{DYN_NS}hasDataPointCount",
            f"{DYN_NS}hasColumnCount",
        }
        # File format derived from extension.
        assert meta[f"{DYN_NS}hasFileFormat"] == "csv"
        # Sample + column counts pulled from the DataFrame shape.
        assert meta[f"{DYN_NS}hasDataPointCount"] == len(payload["dataframe"])
        assert meta[f"{DYN_NS}hasColumnCount"] == len(
            payload["dataframe"].columns,
        )
        # File size is positive.
        assert meta[f"{DYN_NS}hasFileSize"] > 0

    def test_normalize_units_invoked_with_df_copy(
        self, page, fresh_state, tmp_path, monkeypatch,
    ):
        # Verify _on_data_loaded passes the COPY (not the original) so the
        # normalization runs on the page's own frame.
        captured: list = []

        def _spy(df, cm, um):
            captured.append((df, cm, um))
            df["Incident (V)"] *= 2.0

        monkeypatch.setattr(page, "_normalize_units", _spy)
        payload = self._make_payload(tmp_path)
        page._on_data_loaded(payload)
        assert len(captured) == 1
        # What _normalize_units converts is what lands on state (rounded to
        # the stored decimals); the loader's original is not touched.
        assert captured[0][0] is not payload["dataframe"]
        assert fresh_state.raw_df["Incident (V)"].iloc[-1] == 2.0
        assert payload["dataframe"]["Incident (V)"].iloc[-1] == 1.0


# ============================================================================
# Computed sampling interval carries dc:source + prov:wasGeneratedBy (H9)
# ============================================================================

_DCT = Namespace("http://purl.org/dc/terms/")
_PROV = Namespace("http://www.w3.org/ns/prov#")


class TestSamplingIntervalProvenance:

    @pytest.fixture
    def loaded_page(self, page, fresh_state):
        """Page state as ``_on_data_loaded`` leaves it, minus the CSV."""
        fresh_state.raw_df = pd.DataFrame({
            "t": [0.0, 0.001, 0.002],
            "inc": [0.0, 0.1, 0.2],
            "tra": [0.0, 0.05, 0.1],
        })
        fresh_state.column_mapping = {
            "time": "t", "incident": "inc", "transmitted": "tra",
        }
        fresh_state.sampling_interval = 1.0  # us
        fresh_state.total_samples = 3
        return page

    def test_every_sampling_interval_node_is_stamped(self, loaded_page):
        g = loaded_page._build_page_graph()
        assert g is not None
        nodes = list(g.objects(None, URIRef(f"{DYN_NS}hasSamplingInterval")))
        # One per mapped column (time, incident, transmitted).
        assert len(nodes) == 3
        placeholder = URIRef(f"{DYN_NS}_val_equipment")
        for node in nodes:
            assert isinstance(node, BNode)
            assert set(g.objects(node, _DCT.source)) == {
                Literal(COMPUTED_SOURCE, datatype=XSD.string)
            }
            assert set(g.objects(node, _PROV.wasGeneratedBy)) == {placeholder}

    def test_no_interval_writes_no_node(self, loaded_page, fresh_state):
        """Without a measured interval nothing is stamped (or invented)."""
        fresh_state.sampling_interval = None
        g = loaded_page._build_page_graph()
        assert g is not None
        assert list(g.objects(None, URIRef(f"{DYN_NS}hasSamplingInterval"))) == []
        assert list(g.subject_objects(_PROV.wasGeneratedBy)) == []
