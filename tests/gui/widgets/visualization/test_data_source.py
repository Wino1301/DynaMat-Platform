"""Unit tests for dynamat.gui.widgets.visualization.data_source.

Covers the pure identity helpers on PlotDataSource (label + the material
grouping key used by the aggregate overlay). Discovery / load are
filesystem-bound and exercised elsewhere; here only the in-memory logic is
pinned.

Validates that:
- ``material`` extracts the middle token of a ``DYNML-<material>-<NNNN>`` id,
  keeps a composite code intact, and falls back to the whole id for
  off-scheme (opened-file) sources.
- ``label`` strips the ``DYNML-`` prefix and tags the kind (run for sim).
- ``discover_tests`` finds simulation stress-strain CSVs nested in SimRun
  subfolders and attaches them to the specimen's TestFiles.
- ``load_sim_source`` reads a SimRun CSV, tags it ``simulation`` with the run
  name, and resolves base columns to their ontology series types.
- Each entry carries the specimen's material and batch, and compares unequal
  once one of its files changed; only a changed specimen record is parsed
  again.
- ``test_values`` takes a test's values from its records and from its
  curve up to the response end, whatever is missing or unreadable.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from dynamat.gui.widgets.visualization import data_source as ds
from dynamat.gui.widgets.visualization.data_source import (
    PlotDataSource,
    discover_tests,
    load_series_uncertainty,
    load_sim_source,
)


def _source(specimen_id: str, kind: str = "processed") -> PlotDataSource:
    return PlotDataSource(
        specimen_id=specimen_id,
        test_id=f"{specimen_id}_SHPBTest",
        kind=kind,
        path=Path("unused.parquet"),
        dataframe=pd.DataFrame({"a": [1.0]}),
    )


class TestMaterial:

    def test_simple_material_code(self):
        assert _source("DYNML-A356-0001").material == "A356"

    def test_composite_material_code_kept_intact(self):
        assert _source("DYNML-SS316A356-0012").material == "SS316A356"

    def test_off_scheme_id_falls_back_to_whole_id(self):
        # An opened arbitrary file: stem doesn't follow DYNML-<mat>-<NNNN>.
        stem = "DYNML_A356_0001_SHPBTest_raw"
        assert _source(stem).material == stem


class TestLabel:

    def test_label_strips_prefix_and_tags_kind(self):
        assert _source("DYNML-A356-0001", "processed").label == "A356-0001 (processed)"

    def test_label_raw_kind(self):
        assert _source("DYNML-SS316-0040", "raw").label == "SS316-0040 (raw)"

    def test_label_simulation_tags_run(self):
        src = PlotDataSource(
            specimen_id="DYNML-SS316-0009",
            test_id="SimRun_001",
            kind="simulation",
            path=Path("unused.csv"),
            dataframe=pd.DataFrame({"a": [1.0]}),
            run_name="SimRun_001",
        )
        assert src.label == "SS316-0009 SimRun_001"


# ---------------------------------------------------------------- sim files

_SIM_CSV = "time,strain,stress,true_strain,true_stress\n0,0,0,0,0\n1,0.01,200,0.01,205\n"

_SIM_SERIES_TYPES = {
    "true_stress": {
        "series_type": "https://dynamat.utep.edu/ontology#TrueStress",
        "quantity_kind": "qk",
        "unit": "http://qudt.org/vocab/unit/MegaPA",
        "legend_template": "True Stress ({analysis_method})",
        "class_uri": "cu",
    },
    "true_strain": {
        "series_type": "https://dynamat.utep.edu/ontology#TrueStrain",
        "quantity_kind": "qk",
        "unit": "http://qudt.org/vocab/unit/UNITLESS",
        "legend_template": "True Strain ({analysis_method})",
        "class_uri": "cu",
    },
}


class _StubDQ:
    def get_series_type_metadata(self):
        return dict(_SIM_SERIES_TYPES)


class _StubOM:
    def __init__(self):
        self.reload_count = 0
        self.domain_queries = _StubDQ()


_SPECIMEN_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
dyn:DYNML_SS316_0009 a dyn:Specimen ;
    dyn:hasMaterial dyn:SS316 ;
    dyn:hasSpecimenBatchID dyn:BATCH_SS316_2025_02 .
"""


@pytest.fixture
def specimen_tree(tmp_path, monkeypatch):
    """A specimen folder with a top-level processed file + a nested SimRun CSV."""
    spec = tmp_path / "DYNML-SS316-0009"
    (spec / "processed").mkdir(parents=True)
    (spec / "DYNML-SS316-0009_specimen.ttl").write_text(_SPECIMEN_TTL, encoding="utf-8")
    (spec / "processed" / "DYNML_SS316_0009_SHPBTest_processed.csv").write_text(
        "true_strain_3w,true_stress_1w\n0,0\n", encoding="utf-8"
    )
    run = spec / "DYNML-SS316-0009_SimRun_001" / "processed"
    run.mkdir(parents=True)
    (run / "DYNML-SS316-0009_Sim_001_stress_strain.csv").write_text(
        _SIM_CSV, encoding="utf-8"
    )
    monkeypatch.setattr(ds.config, "specimen_roots", lambda: [tmp_path])
    return tmp_path


class TestSimDiscovery:

    def test_sim_csv_attached_to_specimen(self, specimen_tree):
        tests = discover_tests()
        ss = [t for t in tests if t.specimen_id == "DYNML-SS316-0009"]
        assert len(ss) == 1
        assert ss[0].has_sim is True
        assert len(ss[0].sim_csvs) == 1
        assert ss[0].sim_csvs[0].name == "DYNML-SS316-0009_Sim_001_stress_strain.csv"

    def test_processed_still_discovered_alongside_sim(self, specimen_tree):
        ss = [t for t in discover_tests() if t.specimen_id == "DYNML-SS316-0009"][0]
        assert ss.has_processed is True

    def test_batch_id_read_from_specimen_ttl(self, specimen_tree):
        ss = [t for t in discover_tests() if t.specimen_id == "DYNML-SS316-0009"][0]
        assert ss.batch_id == "BATCH_SS316_2025_02"

    def test_material_read_from_specimen_ttl(self, specimen_tree):
        assert discover_tests()[0].material == "SS316"

    @pytest.mark.parametrize("name", [
        "processed/DYNML_SS316_0009_SHPBTest_processed.csv",
        "DYNML_SS316_0009_SHPBTest.ttl",
        "DYNML-SS316-0009_SimRun_001/processed/DYNML-SS316-0009_Sim_001_stress_strain.csv",
    ])
    def test_a_changed_file_makes_another_entry(self, specimen_tree, name):
        first = discover_tests()
        assert discover_tests() == first
        path = specimen_tree / "DYNML-SS316-0009" / name
        path.touch()
        os.utime(path, (1_000_000_000, 1_000_000_000))
        assert discover_tests() != first

    def test_an_unchanged_specimen_record_is_parsed_once(self, specimen_tree):
        discover_tests()
        parsed = ds._parse_specimen_facts.cache_info().misses
        discover_tests()
        assert ds._parse_specimen_facts.cache_info().misses == parsed
        ttl = specimen_tree / "DYNML-SS316-0009" / "DYNML-SS316-0009_specimen.ttl"
        ttl.write_text(_SPECIMEN_TTL.replace("dyn:SS316 ", "dyn:SS316_A356 "), encoding="utf-8")
        assert discover_tests()[0].material == "SS316_A356"


class TestLoadSimSource:

    def test_loads_simulation_kind_with_run_name(self, specimen_tree):
        ss = [t for t in discover_tests() if t.specimen_id == "DYNML-SS316-0009"][0]
        src = load_sim_source(ss.specimen_id, ss.sim_csvs[0], _StubOM())
        assert src.kind == "simulation"
        assert src.run_name == "SimRun_001"
        assert "true_stress" in src.columns

    def test_columns_resolve_to_shared_series_types(self, specimen_tree):
        ss = [t for t in discover_tests() if t.specimen_id == "DYNML-SS316-0009"][0]
        src = load_sim_source(ss.specimen_id, ss.sim_csvs[0], _StubOM())
        st, method = src.series_key("true_stress")
        assert st.endswith("#TrueStress")  # same URI an experiment column carries
        assert method is None
        assert src.column_meta["true_stress"]["legend_name"] == "True Stress"

    def test_unknown_column_series_key_falls_back(self, specimen_tree):
        ss = [t for t in discover_tests() if t.specimen_id == "DYNML-SS316-0009"][0]
        src = load_sim_source(ss.specimen_id, ss.sim_csvs[0], _StubOM())
        # 'stress' isn't in the stub's series-type payload -> bare-name fallback.
        assert src.series_key("stress") == ("stress", None)


# --------------------------------------------------------------- uncertainty

_TEST_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:S_true_stress_1w a dyn:DataSeries, dyn:ProcessedData ;
    dyn:hasColumnName "true_stress_1w" ;
    qudt:relativeStandardUncertainty 3.045841e-02 .

dyn:S_strain_1w a dyn:DataSeries, dyn:ProcessedData ;
    dyn:hasColumnName "strain_1w" ;
    qudt:relativeStandardUncertainty 1.026789e-02 .

dyn:S_incident a dyn:DataSeries, dyn:RawSignal ;
    dyn:hasColumnName "incident" .
"""


class TestLoadSeriesUncertainty:

    def test_maps_column_to_relative_uncertainty(self, tmp_path):
        ttl = tmp_path / "DYNML_SS316_0009_SHPBTest.ttl"
        ttl.write_text(_TEST_TTL, encoding="utf-8")
        unc = load_series_uncertainty(ttl)
        assert unc["true_stress_1w"] == pytest.approx(0.03045841)
        assert unc["strain_1w"] == pytest.approx(0.01026789)

    def test_series_without_uncertainty_omitted(self, tmp_path):
        ttl = tmp_path / "t.ttl"
        ttl.write_text(_TEST_TTL, encoding="utf-8")
        unc = load_series_uncertainty(ttl)
        assert "incident" not in unc  # raw signal carries no uncertainty

    def test_missing_file_returns_empty(self, tmp_path):
        assert load_series_uncertainty(tmp_path / "nope.ttl") == {}


class TestUncertaintyOf:

    def test_returns_value_or_none(self):
        src = PlotDataSource(
            specimen_id="DYNML-SS316-0009",
            test_id="t",
            kind="processed",
            path=Path("unused"),
            dataframe=pd.DataFrame({"true_stress_1w": [1.0]}),
            rel_uncertainty={"true_stress_1w": 0.03},
        )
        assert src.uncertainty_of("true_stress_1w") == 0.03
        assert src.uncertainty_of("strain_1w") is None


class TestTestValues:

    _TTL = """@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .
dyn:DYNML_SS316_0009_SHPBTest dyn:hasAlignmentParams [ dyn:hasResponseEndIndex 4 ] ;
    dyn:hasStrikerVelocity [ a qudt:QuantityValue ; qudt:numericValue 20.0 ; qudt:unit unit:M-PER-SEC ] .
"""
    _SPECIMEN_TTL = """@prefix dyn: <https://dynamat.utep.edu/ontology#> .
dyn:DYNML_SS316_0009 a dyn:Specimen ; dyn:hasMaterial dyn:SS316 .
"""
    # Before time zero, loading, loading, below 80 % of the peak, after the response.
    _ROWS = """time_windowed,true_strain_3w,true_stress_1w,true_strain_rate_3w
-1,0.00,0,9000
0,0.01,400,1000
1,0.02,500,2000
2,0.03,100,10
3,0.90,900,10
"""

    @staticmethod
    def _by_name(values):
        return {key[1].rsplit("#")[-1]: value for key, value in values.items()}

    @pytest.fixture
    def folder(self, tmp_path):
        folder = tmp_path / "DYNML-SS316-0009"
        (folder / "processed").mkdir(parents=True)
        (folder / "DYNML_SS316_0009_SHPBTest.ttl").write_text(self._TTL, encoding="utf-8")
        (folder / "DYNML-SS316-0009_specimen.ttl").write_text(self._SPECIMEN_TTL, encoding="utf-8")
        (folder / "processed" / "p.csv").write_text(self._ROWS, encoding="utf-8")
        return folder

    def _test(self, folder, **files):
        return ds.TestFiles(
            specimen_id="DYNML-SS316-0009", test_id="DYNML_SS316_0009_SHPBTest", **files)

    def test_records_and_curve(self, folder, ontology_manager):
        test = self._test(folder, processed_csv=folder / "processed" / "p.csv")
        assert self._by_name(ds.test_values(test, ontology_manager)) == {
            "hasStrikerVelocity": 20.0, "hasMaterial": "SS316",
            "mean_strain_rate": 1500.0, "peak_stress": 500.0, "max_strain": 0.02}

    def test_records_only(self, folder, ontology_manager):
        test = self._test(folder, raw_csv=folder / "raw" / "r.csv")
        assert set(self._by_name(ds.test_values(test, ontology_manager))) == {
            "hasStrikerVelocity", "hasMaterial"}

    def test_simulation_only(self, folder, ontology_manager):
        csv = folder / "DYNML-SS316-0009_SimRun_001" / "processed" / "s.csv"
        test = ds.TestFiles(
            specimen_id="DYNML-SS316-0009", test_id="DYNML-SS316-0009", sim_csvs=(csv,))
        assert self._by_name(ds.test_values(test, ontology_manager)) == {"hasMaterial": "SS316"}

    def test_unreadable_files(self, folder, ontology_manager):
        (folder / "DYNML_SS316_0009_SHPBTest.ttl").write_text("not turtle", encoding="utf-8")
        (folder / "processed" / "p.csv").write_text("", encoding="utf-8")
        test = self._test(folder, processed_csv=folder / "processed" / "p.csv")
        assert self._by_name(ds.test_values(test, ontology_manager)) == {"hasMaterial": "SS316"}

    def test_a_saved_record_is_read_again(self, folder, ontology_manager):
        test = self._test(folder, raw_csv=folder / "raw" / "r.csv")
        ds.test_values(test, ontology_manager)
        ttl = folder / "DYNML_SS316_0009_SHPBTest.ttl"
        ttl.write_text(self._TTL.replace("20.0", "21.25"), encoding="utf-8")
        values = self._by_name(ds.test_values(test, ontology_manager))
        assert values["hasStrikerVelocity"] == 21.25


class TestLoadSourceFileStatus:
    """A source says whether its file is the one the record describes (2026-12-15)."""

    def test_status(self, specimen_tree, ontology_manager):
        from rdflib import Graph, Literal

        from dynamat.ontology import payload_checksum as PC

        (test,) = [t for t in discover_tests() if t.has_processed]
        assert ds.load_source(test, "processed", ontology_manager).file_status == PC.NOT_RECORDED

        record, node = Graph(), PC.DYN[f"{test.test_id}_processed_csv"]
        record.add((node, PC.DYN.hasFileName, Literal(test.processed_csv.name)))
        PC.write_checksum(record, node, PC.digest_file(test.processed_csv))
        record.serialize(test.processed_csv.parents[1] / f"{test.test_id}.ttl", format="turtle")
        assert ds.load_source(test, "processed", ontology_manager).file_status == PC.SAME

        test.processed_csv.write_text("true_strain_3w,true_stress_1w\n0,1\n", encoding="utf-8")
        source = ds.load_source(test, "processed", ontology_manager)
        assert source.file_status == PC.DIFFERS and len(source.dataframe) == 1


class TestLoadSourceResponseEnd:
    """A processed source is read up to the test's response end; raw never (2026-12-10)."""

    _END_TTL = """@prefix dyn: <https://dynamat.utep.edu/ontology#> .
dyn:DYNML_SS316_0009_SHPBTest dyn:hasAlignmentParams [ dyn:hasResponseEndIndex 3 ] .
"""

    def _test(self, tmp_path, ttl_text):
        spec = tmp_path / "DYNML-SS316-0009"
        (spec / "processed").mkdir(parents=True)
        (spec / "raw").mkdir()
        rows = "true_strain_3w,true_stress_1w\n" + "".join(f"{i * 0.01},{i * 100}\n" for i in range(6))
        processed = spec / "processed" / "DYNML_SS316_0009_SHPBTest_processed.csv"
        processed.write_text(rows, encoding="utf-8")
        raw = spec / "raw" / "DYNML_SS316_0009_SHPBTest_raw.csv"
        raw.write_text("time,incident\n" + "".join(f"{i},{i}\n" for i in range(6)), encoding="utf-8")
        if ttl_text is not None:
            (spec / "DYNML_SS316_0009_SHPBTest.ttl").write_text(ttl_text, encoding="utf-8")
        return ds.TestFiles(specimen_id="DYNML-SS316-0009", test_id="DYNML_SS316_0009_SHPBTest",
                            raw_csv=raw, processed_csv=processed)

    def test_processed_cut_raw_whole(self, tmp_path, ontology_manager):
        test = self._test(tmp_path, self._END_TTL)
        assert len(ds.load_source(test, "processed", ontology_manager).dataframe) == 3
        assert len(ds.load_source(test, "raw", ontology_manager).dataframe) == 6

    def test_no_end_or_no_record_keeps_every_row(self, tmp_path, ontology_manager):
        test = self._test(tmp_path, None)
        assert len(ds.load_source(test, "processed", ontology_manager).dataframe) == 6
