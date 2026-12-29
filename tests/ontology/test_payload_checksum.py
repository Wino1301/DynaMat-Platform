"""
Tests for :mod:`dynamat.ontology.payload_checksum`.

Validates that:
- a digest is the file's SHA-256 (what ``sha256sum`` and Git LFS give), and
  a node holds one, with its algorithm;
- ``compare`` tells the same file, another one, a missing one and one with
  nothing recorded (a checksum of another algorithm counts as nothing);
- ``check_file`` warns once about a changed file and never raises; a Parquet
  file with other bytes but the numbers of its recorded CSV twin is the same;
- ``check_saved_file`` reports a file once per version, and looks again when
  the file or its record changes;
- a run's usages round-trip, and ``compare_run_inputs`` says which changed;
- the save gate accepts a complete checksum and refuses half of one, a
  malformed digest, and a usage without a file or a checksum.

Ontology Terms
--------------
- ``dyn:hasChecksum`` / ``dyn:hasChecksumAlgorithm``
- ``prov:qualifiedUsage`` / ``prov:Usage`` / ``prov:entity``
"""

from __future__ import annotations

import hashlib
import logging

import pandas as pd
import pytest
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import PROV, RDF, XSD

from dynamat.ontology import payload_checksum as PC
from dynamat.ontology.payload_checksum import DYN

NAME = "DYNML_SS316_0040_SHPBTest_processed"
CSV_NODE = DYN[f"{NAME}_csv"]
PARQUET_NODE = DYN[f"{NAME}_parquet"]
ACTIVITY = DYN.JCFIT_SS316_001_CalibActivity


@pytest.fixture
def files(tmp_path):
    """A processed CSV and its Parquet twin, and the graph that describes them."""
    frame = pd.DataFrame({"strain": [0.0, 0.1234567891], "stress": [1.0, float("nan")]})
    csv, parquet = tmp_path / f"{NAME}.csv", tmp_path / f"{NAME}.parquet"
    csv.write_bytes(frame.to_csv(index=False, float_format="%.6e", lineterminator="\r\n").encode())
    frame.to_parquet(parquet, index=False)
    record = Graph()
    for node, path in ((CSV_NODE, csv), (PARQUET_NODE, parquet)):
        record.add((node, DYN.hasFileName, Literal(path.name)))
        PC.write_checksum(record, node, PC.digest_file(path))
    return csv, parquet, record


class TestDigest:
    def test_is_the_sha256_of_the_bytes(self, tmp_path):
        path = tmp_path / "a.csv"
        path.write_bytes(b"time\r\n0\r\n")
        assert PC.digest_file(path) == hashlib.sha256(b"time\r\n0\r\n").hexdigest()
        assert PC.digest_bytes(b"time\r\n0\r\n") == PC.digest_file(path)

    def test_a_node_holds_one(self):
        graph = Graph()
        PC.write_checksum(graph, CSV_NODE, "a" * 64)
        PC.write_checksum(graph, CSV_NODE, "b" * 64)
        assert PC.read_checksums(graph, CSV_NODE) == {"b" * 64}
        assert list(graph.objects(CSV_NODE, DYN.hasChecksumAlgorithm)) == [DYN.SHA256_Checksum]


class TestCompare:
    @pytest.mark.parametrize("digest, recorded, status", [
        ("a", {"a"}, PC.SAME),
        ("a", {"b"}, PC.DIFFERS),
        ("a", {"b", "a"}, PC.SAME),
        (None, {"a"}, PC.MISSING),
        ("a", set(), PC.NOT_RECORDED),
        (None, set(), PC.NOT_RECORDED),
    ])
    def test_status(self, digest, recorded, status):
        assert PC.compare(digest, recorded) == status

    def test_another_algorithm_is_not_compared(self):
        graph = Graph()
        graph.add((CSV_NODE, DYN.hasChecksum, Literal("0" * 32)))
        graph.add((CSV_NODE, DYN.hasChecksumAlgorithm, DYN.MD5_Checksum))
        assert PC.read_checksums(graph, CSV_NODE) == frozenset()


class TestRunInputsListedWithoutAFile:
    """A run whose test was analysed again before the save (``kept_analyses``)."""

    FILES = {f"{DYN}DYNML_X_000{n}_SHPBTest_processed_csv_{str(n) * 8}": str(n) * 64 for n in (1, 2)}
    TESTS = [f"{DYN}DYNML_X_000{n}_SHPBTest" for n in (1, 2, 3)]

    def test_named_beside_the_others(self):
        check = PC.compare_run_inputs(self.FILES, self.FILES, self.TESTS)
        assert check.unlinked == (self.TESTS[2],) and not check.ok
        assert check.summary().endswith("records no version of them: DYNML_X_0003")

    def test_not_for_a_run_that_recorded_none(self):
        assert PC.compare_run_inputs({}, self.FILES, self.TESTS) == PC.RunInputCheck()

    def test_all_linked(self):
        assert PC.compare_run_inputs(self.FILES, self.FILES, self.TESTS[:2]).ok


class TestCheckFile:
    def test_same(self, files, caplog):
        csv, parquet, record = files
        with caplog.at_level(logging.WARNING):
            assert PC.check_file(csv, record) == PC.SAME
            assert PC.check_file(parquet, record) == PC.SAME
        assert not caplog.records

    def test_changed_file_warns(self, files, caplog):
        csv, _, record = files
        csv.write_bytes(csv.read_bytes().replace(b"\r\n", b"\n"))
        with caplog.at_level(logging.WARNING):
            assert PC.check_file(csv, record) == PC.DIFFERS
        assert [csv.name in r.getMessage() for r in caplog.records] == [True]

    def test_missing_and_undescribed(self, files, tmp_path):
        csv, _, record = files
        csv.unlink()
        assert PC.check_file(csv, record) == PC.MISSING
        assert PC.check_file(tmp_path / "other.csv", record) == PC.NOT_RECORDED
        assert PC.check_file(csv, Graph()) == PC.NOT_RECORDED

    def test_parquet_with_the_same_numbers_is_the_same(self, files):
        """What a regeneration under another pyarrow version gives."""
        _, parquet, record = files
        pd.read_parquet(parquet).to_parquet(parquet, index=False, compression="gzip")
        assert PC.digest_file(parquet) not in PC.read_checksums(record, PARQUET_NODE)
        assert PC.check_file(parquet, record) == PC.SAME

    @pytest.mark.parametrize("change", ["value", "rows", "columns", "garbage", "csv too"])
    def test_parquet_with_other_numbers_differs(self, files, change):
        csv, parquet, record = files
        frame = pd.read_parquet(parquet)
        if change == "value":
            frame.loc[1, "strain"] *= 1.001
        elif change == "rows":
            frame = frame.iloc[:1]
        elif change == "columns":
            frame = frame.rename(columns={"stress": "other"})
        frame.to_parquet(parquet, index=False, compression="gzip")
        if change == "garbage":
            parquet.write_bytes(b"not parquet")
        if change == "csv too":
            csv.write_bytes(csv.read_bytes() + b"\r\n")
        assert PC.check_file(parquet, record) == PC.DIFFERS


class TestCheckSavedFile:
    def test_reported_once_per_version(self, files, tmp_path, caplog):
        csv, _, record = files
        record_path = tmp_path / "record.ttl"
        record.serialize(record_path, format="turtle")
        assert PC.check_saved_file(csv, record_path) == PC.SAME
        csv.write_bytes(b"strain\r\n0\r\n")
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                assert PC.check_saved_file(csv, record_path) == PC.DIFFERS
        assert len(caplog.records) == 1
        # Analysed again: the record now describes the file on disk.
        PC.write_checksum(record, CSV_NODE, PC.digest_file(csv))
        record.add((CSV_NODE, DYN.hasFileSize, Literal(1)))
        record.serialize(record_path, format="turtle")
        assert PC.check_saved_file(csv, record_path) == PC.SAME

    @pytest.mark.parametrize("text", [None, "not turtle {"])
    def test_without_a_readable_record(self, files, tmp_path, text):
        record_path = tmp_path / "record.ttl"
        if text is not None:
            record_path.write_text(text, encoding="utf-8")
        assert PC.check_saved_file(files[0], record_path) == PC.NOT_RECORDED


class TestRunInputs:
    USED = {str(CSV_NODE): "a" * 64, str(DYN.DYNML_SS316_0041_SHPBTest_processed_csv): "b" * 64}

    def test_round_trip(self):
        graph = Graph()
        PC.write_used_files(graph, ACTIVITY, self.USED)
        again = Graph().parse(data=graph.serialize(format="turtle"), format="turtle")
        assert PC.read_used_files(again, ACTIVITY) == self.USED
        assert len(list(again.subjects(RDF.type, PROV.Usage))) == 2

    def test_a_run_without_any(self):
        assert PC.read_used_files(Graph(), ACTIVITY) == {}
        check = PC.compare_run_inputs({}, self.USED)
        assert not check.ok and "did not record" in check.summary()

    def test_unchanged(self):
        check = PC.compare_run_inputs(self.USED, {**self.USED, "other": "c" * 64})
        assert check.ok and check.summary() == "All 2 input files are the ones the saved run read"

    def test_changed_and_missing(self):
        check = PC.compare_run_inputs(self.USED, {str(CSV_NODE): "c" * 64})
        assert check.changed == (str(CSV_NODE),) and len(check.missing) == 1
        assert check.summary() == (
            "1 of 2 input files changed since the saved run: DYNML_SS316_0040; "
            "1 of 2 input files not loaded now: DYNML_SS316_0041")

    CARDS = {f"{DYN}SS316_JCBounds_001": "c" * 64, f"{DYN}JCPINN_SS316_003_CalibCard": "d" * 64}

    def test_cards_unchanged(self):
        check = PC.compare_run_inputs(self.USED, self.USED, cards=self.CARDS, cards_now=self.CARDS)
        assert check.ok and not check.differences and check.cards == 2
        assert check.summary() == ("All 2 input files are the ones the saved run read; "
                                   "its 2 cards hold the values it read")

    def test_cards_changed_and_missing(self):
        now = {f"{DYN}SS316_JCBounds_001": "e" * 64, f"{DYN}JCPINN_SS316_003_CalibCard": None}
        check = PC.compare_run_inputs(self.USED, self.USED, cards=self.CARDS, cards_now=now)
        assert check.cards_changed == (f"{DYN}SS316_JCBounds_001",)
        assert check.cards_missing == (f"{DYN}JCPINN_SS316_003_CalibCard",)
        assert not check.ok and check.differences
        assert check.summary() == (
            "All 2 input files are the ones the saved run read; "
            "1 of 2 cards hold other values than the saved run read: SS316_JCBounds_001; "
            "1 of 2 cards not found now: JCPINN_SS316_003_CalibCard")

    def test_a_run_without_card_checksums_says_nothing_of_them(self):
        check = PC.compare_run_inputs(self.USED, self.USED, cards_now=self.CARDS)
        assert check.cards == 0 and "card" not in check.summary()

    def test_a_long_list_is_counted(self):
        assert PC.shorten_names([f"T{i}" for i in range(7)]) == "T0, T1, T2, T3, T4 and 2 more"


class TestVersions:
    """A processed file's node is named after its bytes (2026-12-19)."""

    TEST = "DYNML_SS316_0040_SHPBTest"

    @pytest.mark.parametrize("file_format", ["csv", "parquet"])
    def test_name(self, file_format):
        name = PC.processed_file_name(self.TEST, file_format, "1f0c9a3e" + "0" * 56)
        assert name == f"{self.TEST}_processed_{file_format}_1f0c9a3e"
        assert PC.without_version(str(DYN[name])) == str(DYN[f"{self.TEST}_processed_{file_format}"])

    def test_only_a_version_is_cut(self):
        for name in (f"{NAME}_csv", f"{self.TEST}_raw_csv", "ELASTIC_SHPB_20261120_0145", self.TEST):
            assert PC.without_version(str(DYN[name])) == str(DYN[name])

    def test_a_run_saved_with_the_old_name_compares(self):
        old, same, other = str(CSV_NODE), "a" * 64, "b" * 64
        new = {digest: str(DYN[PC.processed_file_name(self.TEST, "csv", digest)])
               for digest in (same, other)}
        assert not PC.compare_run_inputs({old: same}, {new[same]: same}).changed
        for recorded in ({old: same}, {new[same]: same}):
            assert len(PC.compare_run_inputs(recorded, {new[other]: other}).changed) == 1

    def test_a_used_file_is_an_input(self):
        graph = Graph()
        PC.write_used_files(graph, ACTIVITY, {str(CSV_NODE): "a" * 64})
        assert list(graph.objects(ACTIVITY, PROV.used)) == [CSV_NODE]


MESH_NODE = DYN.BATCH_SS316_2025_02_Model_001_KFile
CARD = DYN.JCPINN_SS316_Ensemble_001_CalibCard


class TestOtherInputs:
    """A mesh file and a card beside the test files (2026-12-22)."""

    def _run(self):
        graph = Graph()
        PC.write_used_files(graph, ACTIVITY, {str(CSV_NODE): "a" * 64, str(MESH_NODE): "b" * 64})
        graph.add((ACTIVITY, PROV.used, CARD))
        PC.write_used_values(graph, ACTIVITY, {str(CARD): "c" * 64})
        return Graph().parse(data=graph.serialize(format="turtle"), format="turtle")

    def test_test_files_alone_are_test_files(self):
        assert PC.read_used_files(self._run(), ACTIVITY) == {str(CSV_NODE): "a" * 64}

    def test_every_file_is_an_input(self):
        assert PC.read_used_inputs(self._run(), ACTIVITY) == {
            str(CSV_NODE): "a" * 64, str(MESH_NODE): "b" * 64}

    def test_a_card_is_read_by_its_values(self):
        graph = self._run()
        assert PC.read_used_values(graph, ACTIVITY) == {str(CARD): "c" * 64}
        assert sorted(map(str, graph.objects(ACTIVITY, PROV.used))) == sorted(
            map(str, (CSV_NODE, MESH_NODE, CARD)))

    def test_a_card_usage_adds_no_link(self):
        graph = Graph()
        PC.write_used_values(graph, ACTIVITY, {str(CARD): "c" * 64})
        assert list(graph.objects(ACTIVITY, PROV.used)) == []

    @pytest.mark.parametrize("name, is_test", [
        (f"{NAME}_csv", True),
        ("DYNML_SS316_0040_SHPBTest_processed_csv_1f0c9a3e", True),
        ("DYNML_SS316_0040_SHPBTest_raw_csv", True),
        ("BATCH_SS316_2025_02_Model_001_KFile", False),
        ("JCPINN_SS316_Ensemble_001_CalibCard", False),
    ])
    def test_is_test_file(self, name, is_test):
        assert PC.is_test_file(str(DYN[name])) is is_test


class TestDerivation:
    PARENT = DYN.JCPINN_SS316_001_CalibCard

    def test_round_trip(self):
        graph = Graph()
        PC.write_derivation(graph, CARD, str(self.PARENT), "d" * 64)
        again = Graph().parse(data=graph.serialize(format="turtle"), format="turtle")
        assert PC.read_derivations(again, CARD) == {str(self.PARENT): "d" * 64}
        assert list(again.objects(CARD, PROV.wasDerivedFrom)) == [self.PARENT]
        assert len(list(again.subjects(RDF.type, PROV.Derivation))) == 1

    def test_without_a_checksum_the_link_alone(self):
        graph = Graph()
        PC.write_derivation(graph, CARD, str(self.PARENT), None)
        assert list(graph.objects(CARD, PROV.wasDerivedFrom)) == [self.PARENT]
        assert PC.read_derivations(graph, CARD) == {}
        assert list(graph.objects(CARD, PROV.qualifiedDerivation)) == []


class TestScoredFiles:
    """The files a validation set was scored on, kept off the activity (H34)."""

    SET = DYN.JCPINN_SS316_029_ValidationSet
    FILE = DYN.DYNML_SS316_0039_SHPBTest_processed_csv_d9d1efa8

    def test_round_trip(self):
        graph = Graph()
        PC.write_scored_files(graph, self.SET, {str(self.FILE): "d" * 64})
        again = Graph().parse(data=graph.serialize(format="turtle"), format="turtle")
        assert PC.read_scored_files(again, self.SET) == {str(self.FILE): "d" * 64}
        node, = again.objects(self.SET, DYN.hasScoredFile)
        assert again.value(node, DYN.hasChecksumAlgorithm) == PC.FILE_DIGEST

    def test_not_a_run_input(self):
        graph = Graph()
        PC.write_scored_files(graph, self.SET, {str(self.FILE): "d" * 64})
        assert not list(graph.triples((None, PROV.used, None)))
        assert not list(graph.triples((None, PROV.qualifiedUsage, None)))

    def test_a_set_saved_without_them(self):
        assert PC.read_scored_files(Graph(), self.SET) == {}


class TestGate:
    """``dyn:ChecksumShape``, ``dyn:UsageShape`` and ``dyn:DerivationShape``, through the save gate."""

    @staticmethod
    def _messages(graph, ontology_manager):
        from dynamat.ontology.input_contract import get_cached_contract

        report = get_cached_contract(ontology_manager).validate_graph(graph, merge_ontology=False)
        return [str(v.message) for v in report.violations]

    @staticmethod
    def _usage(graph):
        usage = BNode()
        graph.add((ACTIVITY, PROV.qualifiedUsage, usage))
        return usage

    def test_complete(self, ontology_manager):
        graph = Graph()
        PC.write_checksum(graph, CSV_NODE, "a" * 64)
        PC.write_used_files(graph, ACTIVITY, TestRunInputs.USED)
        assert self._messages(graph, ontology_manager) == []

    @pytest.mark.parametrize("digest, algorithm, message", [
        ("a" * 64, None, "must name its algorithm"),
        (None, DYN.SHA256_Checksum, "one SHA-256 digest"),
        ("A" * 64, DYN.SHA256_Checksum, "one SHA-256 digest"),
        ("a" * 63, DYN.SHA256_Checksum, "one SHA-256 digest"),
        ("a" * 64, DYN.MD5_Checksum, "must name its algorithm"),
    ])
    def test_half_or_malformed(self, ontology_manager, digest, algorithm, message):
        graph = Graph()
        if digest:
            graph.add((CSV_NODE, DYN.hasChecksum, Literal(digest, datatype=XSD.string)))
        if algorithm:
            graph.add((CSV_NODE, DYN.hasChecksumAlgorithm, algorithm))
        messages = self._messages(graph, ontology_manager)
        assert len(messages) == 1 and message in messages[0]

    def test_usage_needs_its_file_and_checksum(self, ontology_manager):
        graph = Graph()
        PC.write_checksum(graph, self._usage(graph), "a" * 64)
        assert ["prov:entity" in m for m in self._messages(graph, ontology_manager)] == [True]
        graph = Graph()
        graph.add((self._usage(graph), PROV.entity, URIRef(CSV_NODE)))
        assert ["as it was read" in m for m in self._messages(graph, ontology_manager)] == [True]

    def test_cards_and_derivations_complete(self, ontology_manager):
        graph = Graph()
        PC.write_checksum(graph, CARD, "a" * 64, PC.VALUE_DIGEST)
        PC.write_used_values(graph, ACTIVITY, {str(CARD): "b" * 64})
        PC.write_derivation(graph, CARD, str(TestDerivation.PARENT), "c" * 64)
        assert self._messages(graph, ontology_manager) == []

    def test_derivation_needs_its_card_and_checksum(self, ontology_manager):
        graph = Graph()
        derivation = BNode()
        graph.add((CARD, PROV.qualifiedDerivation, derivation))
        PC.write_checksum(graph, derivation, "a" * 64, PC.VALUE_DIGEST)
        assert ["prov:entity" in m for m in self._messages(graph, ontology_manager)] == [True]
        graph = Graph()
        derivation = BNode()
        graph.add((CARD, PROV.qualifiedDerivation, derivation))
        graph.add((derivation, PROV.entity, TestDerivation.PARENT))
        assert ["as it was then" in m for m in self._messages(graph, ontology_manager)] == [True]
